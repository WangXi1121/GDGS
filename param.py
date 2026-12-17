import argparse
def parse_args():
    parser = argparse.ArgumentParser(description='SDR Arguments')
    # params for SDE
    parser.add_argument('--sigma_min', type=float, default=0.01, help='Minimum sigma value for score-based model')
    parser.add_argument('--sigma_max', type=float, default=0.5, help='Maximum sigma value for score-based model')
    parser.add_argument('--discretization_steps', type=int, default=50, help='Number of discretization steps for sigma')  # 离散化噪声的个数
    parser.add_argument('--snr', type=float, default=0.5, help='Signal-to-noise ratio for sampling')  # 采样时的信噪比
    parser.add_argument('--guidance_scale', type=float, default=8.5, help='Guidance scale for score-based model')  # 引导强度

    parser.add_argument('--ema_rate', type=float, default=0.99, help='EMA rate for score-based model')  # 指数移动平均
    parser.add_argument('--cuda', type=str, default='0', help='Cuda device')
    parser.add_argument('--seed', type=int, default=2025)
    # gcn Arguments
    parser.add_argument('--n_hid', type=int, default=8, help='Number of hidden units in the model')
    parser.add_argument('--n_layers', type=int, default=2, help='Number of layers in the ui layer')
    parser.add_argument('--s_layers', type=int, default=2, help='Number of layers in uu layer')

    # Optimization Arguments
    parser.add_argument('--lr', type=float, default=4e-3, help='Learning rate for general optimizer')
    parser.add_argument('--difflr', type=float, default=2e-3, help='Learning rate specifically for SDNet')
    parser.add_argument('--reg', type=float, default=1e-4, help='Regularization coefficient')
    parser.add_argument('--y', type=float, default=0.6, help='loss coefficient')
    parser.add_argument('--decay', type=float, default=0.9, help='Learning rate decay factor per epoch')
    parser.add_argument('--decay_step', type=int, default=5, help='Number of epochs between learning rate decay steps')  #
    parser.add_argument('--epoch', type=int, default=200, help='Total number of training epochs')
    parser.add_argument('--batch_size', type=int, default=2048, help='Batch size used during training')
    parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping')

    # Valid/Test Arguments
    parser.add_argument('--topk', type=int, default=20, help='Top-k value used for evaluation metric calculation')
    parser.add_argument('--test_batch_size', type=int, default=1024, help='Batch size used during testing')

    # Data Arguments
    parser.add_argument('--dataset', type=str, default="ciao", help='Name of the dataset to be used')
    parser.add_argument('--save_name', type=str, default='temp', help='Filename used to save the trained model')
    parser.add_argument('--model_dir', type=str, default="./Model/ciao/", help='Directory to store model files')

    # params for the denoiser
    parser.add_argument('--time_type', type=str, default='cat', help='cat or add')
    parser.add_argument('--norm', type=bool, default=True, help='Normalize the input or not')
    parser.add_argument('--emb_size', type=int, default=16, help='timestep embedding size')

    return parser.parse_args()
args = parse_args()


