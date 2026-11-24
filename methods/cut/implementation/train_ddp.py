import time
import os
import sys
import random
import numpy as np
import torch
import torch.distributed as dist
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.visualizer import Visualizer


def setup_distributed(rank, world_size, backend='nccl', init_method='env://', master_addr=None, master_port=None, device_id=None):
    """Initialize the distributed training environment."""
    # CRITICAL: If master_port is explicitly provided, use tcp:// init_method to directly specify the port
    # This bypasses environment variables and ensures the port is used
    if master_port is not None:
        # Use tcp:// init_method to directly specify the port (most reliable method)
        if master_addr is None:
            master_addr = 'localhost'
        actual_init_method = f'tcp://{master_addr}:{master_port}'
        if rank == 0:
            print(f"[DDP setup] Using explicit port via tcp:// init_method: {master_addr}:{master_port}")
    elif init_method == 'env://':
        # Use environment variables (default behavior)
        if 'MASTER_ADDR' not in os.environ:
            if master_addr is not None:
                os.environ['MASTER_ADDR'] = master_addr
            else:
                os.environ['MASTER_ADDR'] = 'localhost'
        # Handle MASTER_PORT: set if not already set
        if 'MASTER_PORT' not in os.environ:
            if master_port is not None:
                os.environ['MASTER_PORT'] = str(master_port)
                if rank == 0:
                    print(f"[DDP setup] Setting MASTER_PORT from parameter: {master_port}")
            else:
                # No parameter and no environment variable, find available port
                import socket
                port = 12345
                while port < 12400:  # Try ports 12345-12399
                    try:
                        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                            s.bind(('', port))
                        os.environ['MASTER_PORT'] = str(port)
                        if rank == 0:
                            print(f"[DDP setup] Auto-selected MASTER_PORT: {port}")
                        break
                    except OSError:
                        port += 1
                else:
                    raise RuntimeError("Could not find an available port in range 12345-12399")
        else:
            # Environment variable is set
            if rank == 0:
                print(f"[DDP setup] Using MASTER_PORT from environment: {os.environ['MASTER_PORT']}")
        actual_init_method = init_method
    else:
        # Use provided init_method as-is
        actual_init_method = init_method

    # Set CUDA device before initializing process group (critical for NCCL)
    # NCCL requires the device to be set before init_process_group
    if device_id is not None:
        torch.cuda.set_device(device_id)
        device = torch.device(f'cuda:{device_id}')
    else:
        device = None

    # Final verification before init_process_group
    if rank == 0:
        if master_port is not None:
            print(f"[DDP setup] Will use port: {master_port} (via {actual_init_method})")
        else:
            final_port = os.environ.get('MASTER_PORT', 'NOT SET')
            print(f"[DDP setup] Will use port from environment: {final_port}")

    # initialize the process group
    # For NCCL, the device must be set via torch.cuda.set_device() before this call
    # PyTorch will automatically use the current device for NCCL
    # NOTE: If master_port is provided, we use tcp:// init_method to directly specify the port
    dist.init_process_group(backend, rank=rank, world_size=world_size, init_method=actual_init_method)


def cleanup_distributed():
    """Clean up the distributed training environment."""
    dist.destroy_process_group()


if __name__ == '__main__':
    opt = TrainOptions().parse()  # get training options
    
    # Check if running under torchrun
    rank = os.environ.get('RANK')
    local_rank = os.environ.get('LOCAL_RANK')
    world_size = os.environ.get('WORLD_SIZE')

    if rank is None or local_rank is None or world_size is None:
        print("Error: This script must be launched using torchrun.")
        print("Usage: torchrun --nproc_per_node=<num_gpus> train_ddp.py <train_options>")
        print("Or use the provided script: bash train_ddp.sh <train_options> <num_gpus> [master_port] [devices]")
        sys.exit(1)

    # Convert to integers
    rank = int(rank)
    local_rank = int(local_rank)
    world_size = int(world_size)

    # Set gpu_ids for this process (needed for base_options parsing)
    opt.gpu_ids = [local_rank]

    # Debug: Print environment and config values BEFORE overriding
    if rank == 0:
        env_port_before = os.environ.get('MASTER_PORT', 'NOT SET')
        print(f"[DDP] MASTER_PORT in environment (before override): {env_port_before}")
        print(f"[DDP] opt.ddp_master_port (from command line): {opt.ddp_master_port}")
    
    # CRITICAL: Check if --ddp_master_port was explicitly passed by checking sys.argv
    # This is the most reliable way to detect if user specified the port
    import sys
    ddp_master_port_explicitly_passed = any('--ddp_master_port' in arg for arg in sys.argv)
    
    if rank == 0:
        print(f"[DDP] --ddp_master_port explicitly passed: {ddp_master_port_explicitly_passed}")
    
    # CRITICAL: Force override MASTER_PORT if user specified --ddp_master_port
    # torchrun may set MASTER_PORT=29500 by default, so we must override it early
    # Priority: command line argument (if explicitly passed) > environment variable > default
    if ddp_master_port_explicitly_passed:
        # User explicitly passed --ddp_master_port, ALWAYS use it and FORCE override env var
        actual_master_port = opt.ddp_master_port
        os.environ['MASTER_PORT'] = str(actual_master_port)
        if rank == 0:
            print(f"[DDP] FORCED override: Using MASTER_PORT from command line: {actual_master_port}")
    elif 'MASTER_PORT' in os.environ:
        # Use environment variable if command line argument was not explicitly passed
        actual_master_port = os.environ['MASTER_PORT']
        if rank == 0:
            print(f"[DDP] Using MASTER_PORT from environment: {actual_master_port}")
    else:
        # Use default
        actual_master_port = opt.ddp_master_port
        if rank == 0:
            print(f"[DDP] Using default MASTER_PORT: {actual_master_port}")
    
    # ALWAYS force set environment variable to actual_master_port right before setup_distributed
    # This ensures it's set even if torchrun tries to override it
    os.environ['MASTER_PORT'] = str(actual_master_port)
    
    # Verify environment variable is set correctly
    if rank == 0:
        print(f"[DDP] MASTER_PORT in environment (after override): {os.environ.get('MASTER_PORT', 'NOT SET')}")
        print(f"[DDP] Will use port: {actual_master_port}")
    
    # Setup distributed training
    setup_distributed(
        rank, world_size,
        backend=opt.ddp_backend,
        init_method=opt.ddp_init_method,
        master_addr=opt.ddp_master_addr,
        master_port=actual_master_port,  # Use determined port
        device_id=local_rank
    )
    
    # Verify final port used
    if rank == 0:
        print(f"[DDP] Final MASTER_PORT after setup: {os.environ.get('MASTER_PORT', 'NOT SET')}")

    # Set device for this process
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    # Create dataset with DistributedSampler
    dataset = create_dataset(opt, rank=rank, world_size=world_size)
    dataset_size = len(dataset)

    # Create model
    model = create_model(opt)
    
    # Only rank 0 prints info
    if rank == 0:
        print('The number of training images = %d' % dataset_size)
        visualizer = Visualizer(opt)  # create a visualizer that display/save images and plots
        opt.visualizer = visualizer
    else:
        opt.visualizer = None
    
    optimize_time = 0.1
    times = []

    # Training loop based on iterations
    total_iterations = opt.total_iterations
    start_iteration = opt.continue_iteration if opt.continue_iteration > 0 else 0
    
    # Create iterator for dataset to handle cycling
    dataset_iter = iter(dataset)
    
    # Initialize model on first iteration
    model_initialized = False
    
    iter_data_time = time.time()
    
    for iteration in range(start_iteration, total_iterations):
        iter_start_time = time.time()
        
        # CRITICAL: Set the same random seed for all ranks at the start of each iteration
        # This ensures all ranks execute the same code path (e.g., flip_equivariance random decisions)
        # Without this, different ranks may execute different branches, causing NCCL collective mismatch
        seed = iteration  # Use iteration as seed to ensure reproducibility
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        # Ensure deterministic behavior for DDP
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Get next batch, restart iterator if exhausted
        try:
            data = next(dataset_iter)
        except StopIteration:
            dataset_iter = iter(dataset)
            data = next(dataset_iter)
        
        batch_size = data["A"].size(0)
        
        if iteration % opt.print_freq == 0:
            t_data = iter_start_time - iter_data_time

        # Synchronize CUDA operations in DDP mode
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        optimize_start_time = time.time()
        
        # Initialize model on first iteration
        if not model_initialized:
            model.data_dependent_initialize(data)
            model.setup(opt)  # regular setup: load and print networks; create schedulers
            # CRITICAL: Synchronize all ranks before DDP wrapping to ensure all models are fully initialized
            # This prevents "inconsistent params" error when netF's MLP is lazily initialized
            dist.barrier()
            model.parallelize_ddp(rank, world_size)  # Use DDP instead of DataParallel
            model_initialized = True
        
        model.set_input(data)  # unpack data from dataset and apply preprocessing
        model.optimize_parameters()  # calculate loss functions, get gradients, update network weights
        
        # Synchronize CUDA operations in DDP mode
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        optimize_time = (time.time() - optimize_start_time) / batch_size * 0.005 + 0.995 * optimize_time

        if iteration % opt.display_freq == 0:  # display images on visdom and save images to a HTML file
            save_result = iteration % opt.update_html_freq == 0
            model.compute_visuals()
            # visualizer.display_current_results(model.get_current_visuals(), iteration, save_result)
            # CRITICAL: Synchronize after compute_visuals to ensure all ranks complete any potential collective operations
            dist.barrier()

        if iteration % opt.print_freq == 0 and rank == 0:  # print training losses and save logging information to the disk
            losses = model.get_current_losses()
            # Use iteration for both epoch and iters parameters (for compatibility with visualizer)
            if opt.visualizer is not None:
                opt.visualizer.print_current_losses(iteration, iteration, losses, optimize_time, t_data)
                if opt.display_id is None or opt.display_id > 0:
                    progress = float(iteration) / total_iterations
                    opt.visualizer.plot_current_losses(iteration, progress, losses)

        if iteration % opt.save_latest_freq == 0:  # cache our latest model every <save_latest_freq> iterations
            # CRITICAL: Synchronize all ranks before saving to ensure all collective operations are complete
            dist.barrier()
            if rank == 0:
                print('saving the latest model (iteration %d)' % iteration)
                print(opt.name)  # it's useful to occasionally show the experiment name on console
                save_suffix = 'iter_%d' % iteration if opt.save_by_iter else 'latest'
                model.save_networks(save_suffix)
            # CRITICAL: Synchronize after saving to ensure all ranks are ready for next iteration
            dist.barrier()

        # Save checkpoint at specified intervals (only rank 0)
        if iteration > 0 and iteration % opt.save_per_iteration == 0:
            # CRITICAL: Synchronize all ranks before saving to ensure all collective operations are complete
            dist.barrier()
            if rank == 0:
                print('saving the model at iteration %d' % iteration)
                model.save_networks('latest')
                model.save_networks('iter_%d' % iteration)
            # CRITICAL: Synchronize after saving to ensure all ranks are ready for next iteration
            dist.barrier()

        # Update learning rate (skip first iteration to ensure model is initialized)
        if iteration > 0 and iteration % opt.lr_update_freq == 0:
            model.update_learning_rate(iteration=iteration)
            # CRITICAL: Synchronize after LR update to ensure all ranks have the same LR
            dist.barrier()

        iter_data_time = time.time()
    
    # CRITICAL: Synchronize all ranks before final save to ensure all collective operations are complete
    dist.barrier()
    
    # Save final checkpoint (only rank 0)
    if rank == 0:
        print('Training completed. Saving final checkpoint at iteration %d...' % total_iterations)
        model.save_networks('latest')
        model.save_networks('iter_%d' % total_iterations)
        print('Training finished.')
    
    # Clean up distributed
    cleanup_distributed()

