import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from collections import OrderedDict
from abc import ABC, abstractmethod
from . import networks
import numpy as np


class BaseModel(ABC):
    """This class is an abstract base class (ABC) for models.
    To create a subclass, you need to implement the following five functions:
        -- <__init__>:                      initialize the class; first call BaseModel.__init__(self, opt).
        -- <set_input>:                     unpack data from dataset and apply preprocessing.
        -- <forward>:                       produce intermediate results.
        -- <optimize_parameters>:           calculate losses, gradients, and update network weights.
        -- <modify_commandline_options>:    (optionally) add model-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the BaseModel class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions

        When creating your custom class, you need to implement your own initialization.
        In this fucntion, you should first call <BaseModel.__init__(self, opt)>
        Then, you need to define four lists:
            -- self.loss_names (str list):          specify the training losses that you want to plot and save.
            -- self.model_names (str list):         specify the images that you want to display and save.
            -- self.visual_names (str list):        define networks used in our training.
            -- self.optimizers (optimizer list):    define and initialize optimizers. You can define one optimizer for each network. If two networks are updated at the same time, you can use itertools.chain to group them. See cycle_gan_model.py for an example.
        """
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.device = torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')  # get device name: CPU or GPU
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)  # save all the checkpoints to save_dir
        if opt.preprocess != 'scale_width':  # with [scale_width], input images might have different sizes, which hurts the performance of cudnn.benchmark.
            torch.backends.cudnn.benchmark = True
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0  # used for learning rate policy 'plateau'

    @staticmethod
    def dict_grad_hook_factory(add_func=lambda x: x):
        saved_dict = dict()

        def hook_gen(name):
            def grad_hook(grad):
                saved_vals = add_func(grad)
                saved_dict[name] = saved_vals
            return grad_hook
        return hook_gen, saved_dict

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new model-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): includes the data itself and its metadata information.
        """
        pass

    @abstractmethod
    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        pass

    @abstractmethod
    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        pass

    def setup(self, opt):
        """Load and print networks; create schedulers

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        if self.isTrain:
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]
        if not self.isTrain or opt.continue_train:
            # Support both epoch and iteration loading
            if hasattr(opt, 'continue_iteration') and opt.continue_iteration > 0:
                load_suffix = 'iter_%d' % opt.continue_iteration
            elif hasattr(opt, 'epoch'):
                load_suffix = opt.epoch
            else:
                load_suffix = 'latest'
            self.load_networks(load_suffix)

        self.print_networks(opt.verbose)

    def denormalize_image(self, image):
        """
        反归一化图像，将 [-1, 1] 范围转换回 [0, 1] 范围
        
        Parameters:
            image: numpy array, 归一化后的图像
            
        Returns:
            denormalized_image: numpy array, 反归一化后的图像
        """
        # 原始归一化: (x - 0.5) / 0.5 = 2x - 1
        # 反归一化: (x + 1) / 2
        denorm_image = (image + 1) / 2.0
        
        # 确保值在 [0, 1] 范围内
        denorm_image = np.clip(denorm_image, 0, 1)
        
        return denorm_image
    
    def denormalize_to_uint8(self, image):
        """
        反归一化图像并转换为 uint8 格式，用于保存图像
        
        Parameters:
            image: numpy array, 归一化后的图像
            
        Returns:
            uint8_image: numpy array, uint8 格式的图像
        """
        denorm_image = self.denormalize_image(image)
        uint8_image = (denorm_image * 255).astype(np.uint8)
        
        return uint8_image

    def parallelize(self):
        if not self.opt.gpu_ids:
            return
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                setattr(self, 'net' + name, torch.nn.DataParallel(net, self.opt.gpu_ids))

    def parallelize_ddp(self, rank, world_size):
        """Wrap models with DistributedDataParallel for DDP training.
        
        Parameters:
            rank (int) -- current process rank
            world_size (int) -- total number of processes
        """
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                # Get local rank from environment or use rank
                local_rank = int(os.environ.get('LOCAL_RANK', rank))
                # Move model to the correct device before wrapping
                # Check if model is on CUDA and on the correct device
                if next(net.parameters()).is_cuda:
                    current_device = next(net.parameters()).device
                    if current_device.index != local_rank:
                        net = net.cuda(local_rank)
                else:
                    net = net.cuda(local_rank)
                # Wrap with DDP
                # CRITICAL: find_unused_parameters=False because all parameters participate in backward pass
                # Using find_unused_parameters=True with _set_static_graph() causes conflict:
                # static graph requires unused parameter set to remain constant, but find_unused_parameters
                # allows it to change, leading to collective operation mismatch and NCCL timeout
                # Set broadcast_buffers=False to avoid inplace buffer synchronization issues
                # This is safe for InstanceNorm (which has no buffers) and fixed buffers (filters, labels)
                ddp_net = DDP(net, device_ids=[local_rank], find_unused_parameters=False, broadcast_buffers=False)
                # Set static graph to allow multiple forward passes of the same network in one iteration
                # This is needed for CUT model where netG is called multiple times (forward + calculate_NCE_loss)
                # Static graph is safe here because all parameters are always used (find_unused_parameters=False)
                ddp_net._set_static_graph()
                setattr(self, 'net' + name, ddp_net)

    def data_dependent_initialize(self, data):
        pass

    def eval(self):
        """Make models eval mode during test time"""
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                net.eval()

    def test(self):
        """Forward function used in test time.

        This function wraps <forward> function in no_grad() so we don't save intermediate steps for backprop
        It also calls <compute_visuals> to produce additional visualization results
        """
        with torch.no_grad():
            self.forward()
            self.compute_visuals()

    def compute_visuals(self):
        """Calculate additional output images for visdom and HTML visualization"""
        pass

    def get_image_paths(self):
        """ Return image paths that are used to load current data"""
        return self.image_paths

    def update_learning_rate(self, iteration=None):
        """Update learning rates for all the networks; called periodically during training
        
        Parameters:
            iteration (int, optional) -- current iteration number (for iteration-based LR policies)
        """
        if self.opt.lr_policy == 'linear' and iteration is not None:
            # Manual LR update for linear policy based on iteration
            if hasattr(self.opt, 'n_iters') and hasattr(self.opt, 'n_iters_decay'):
                n_iters = self.opt.n_iters
                n_iters_decay = self.opt.n_iters_decay
            else:
                # Fallback to epoch-based estimation
                n_iters = getattr(self.opt, 'n_epochs', 200) * 1000
                n_iters_decay = getattr(self.opt, 'n_epochs_decay', 200) * 1000
            
            for optimizer in self.optimizers:
                if iteration <= n_iters:
                    lr = self.opt.lr
                elif iteration <= n_iters + n_iters_decay:
                    lr = self.opt.lr * (1.0 - (iteration - n_iters) / float(n_iters_decay + 1))
                else:
                    lr = 0.0
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
        else:
            # Use scheduler for other policies
            for scheduler in self.schedulers:
                if self.opt.lr_policy == 'plateau':
                    scheduler.step(self.metric)
                else:
                    scheduler.step()

        lr = self.optimizers[0].param_groups[0]['lr']
        # print('learning rate = %.7f' % lr)  # Commented out to reduce output

    def get_current_visuals(self):
        """Return visualization images. train.py will display these images with visdom, and save the images to a HTML"""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        """Return traning losses / errors. train.py will print out these errors on console, and save them to a file"""
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, 'loss_' + name))  # float(...) works for both scalar tensor and float number
        return errors_ret

    def save_networks(self, suffix):
        """Save all the networks to the disk.

        Parameters:
            suffix (str or int) -- current iteration or epoch; used in the file name '%s_net_%s.pth' % (suffix, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (suffix, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)

                # CRITICAL: In DDP mode, avoid moving model to CPU as it can cause collective operation mismatch
                # Instead, save the state_dict directly from the DDP-wrapped model's module
                # This is safe because state_dict() creates a copy and doesn't affect the model
                if isinstance(net, torch.nn.parallel.DistributedDataParallel):
                    # DDP-wrapped model: save module's state_dict directly
                    torch.save(net.module.state_dict(), save_path)
                elif len(self.gpu_ids) > 0 and torch.cuda.is_available():
                    # Non-DDP model: use original logic but with no_grad to avoid affecting training
                    with torch.no_grad():
                        state_dict = net.cpu().state_dict()
                        torch.save(state_dict, save_path)
                        net.cuda(self.gpu_ids[0])
                else:
                    torch.save(net.cpu().state_dict(), save_path)

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)"""
        key = keys[i]
        if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var'):
                if getattr(module, key) is None:
                    state_dict.pop('.'.join(keys))
            if module.__class__.__name__.startswith('InstanceNorm') and \
               (key == 'num_batches_tracked'):
                state_dict.pop('.'.join(keys))
        else:
            self.__patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)

    def load_networks(self, suffix):
        """Load all the networks from the disk.

        Parameters:
            suffix (str or int) -- current iteration or epoch; used in the file name '%s_net_%s.pth' % (suffix, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.pth' % (suffix, name)
                if self.opt.isTrain and self.opt.pretrained_name is not None:
                    load_dir = os.path.join(self.opt.checkpoints_dir, self.opt.pretrained_name)
                else:
                    load_dir = self.save_dir

                load_path = os.path.join(load_dir, load_filename)
                net = getattr(self, 'net' + name)
                if isinstance(net, torch.nn.DataParallel):
                    net = net.module
                print('loading the model from %s' % load_path)
                # if you are using PyTorch newer than 0.4 (e.g., built from
                # GitHub source), you can remove str() on self.device
                state_dict = torch.load(load_path, map_location=str(self.device))
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata

                # Checkpoints saved from a DataParallel-wrapped module carry a 'module.' prefix.
                if any(key.startswith('module.') for key in state_dict.keys()):
                    state_dict = OrderedDict(
                        (key[7:] if key.startswith('module.') else key, value)
                        for key, value in state_dict.items()
                    )

                # patch InstanceNorm checkpoints prior to 0.4
                # for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
                #    self.__patch_instance_norm_state_dict(state_dict, net, key.split('.'))
                net.load_state_dict(state_dict)

    def print_networks(self, verbose):
        """Print the total number of parameters in the network and (if verbose) network architecture

        Parameters:
            verbose (bool) -- if verbose: print the network architecture
        """
        print('---------- Networks initialized -------------')
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))
        print('-----------------------------------------------')

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def generate_visuals_for_evaluation(self, data, mode):
        return {}
