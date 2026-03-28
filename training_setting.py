import os
import argparse
uni_parser = argparse.ArgumentParser()
uni_parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
uni_parser.add_argument('--cuda_num', type=str, default='7', help='Which GPU')
uni_parser.add_argument('--valmode', action='store_true', default=False, help='Validate during training pass.')
uni_parser.add_argument('--testmode', type=str, default='test/', help='Export file fold choose')
uni_parser.add_argument('--savemode', type=str, default='target/', help='Export file fold choose')
uni_parser.add_argument('--seed', type=int, default=42, help='Random seed.')
uni_parser.add_argument('--resume_last', action='store_true', default=False)
uni_parser.add_argument('--resume_best', action='store_true', default=False)

uni_parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs to train.')
uni_parser.add_argument('--patience', type=int, default=-1, help='Patience')
uni_parser.add_argument('--lr', type=float, default=1e-5, help='Initial learning rate.')  # 0.01
uni_parser.add_argument('--lr_step', type=float, default=1, help='Initial learning rate.')  # 0.99999
uni_parser.add_argument('--lr_lb', type=float, default=0.001, help='Initial learning rate.')
uni_parser.add_argument('--weight_decay', type=float, default=1e-6, help='Weight decay (L2 loss on parameters).')# 5e-4
uni_parser.add_argument('--warmup', type=int, default=1, help='Learning rate warmup')
uni_parser.add_argument('--dropout', type=float, default=0., help='Dropout Probability')
uni_parser.add_argument('--label_ratio', type=int, default=0, help='Dropout Probability')

uni_parser.add_argument('--nbatch', type=int, default=1, help='Number of self defined batch')
uni_parser.add_argument('--ngbatch', type=int, default=1, help='Number of self defined batch')
uni_parser.add_argument('--fold_idx', type=int, default=1, help='fold idx for multi-split')
uni_parser.add_argument('--dataset', type=str, default='amazon-ratings**ogbn-arxiv**Facebook**roman-empire', help='Type of dataset')
uni_parser.add_argument('--target', type=str, default='', help='Type of dataset')

uni_parser.add_argument('--llm', type=str, default='minilm', help='Type of language encoder')
uni_parser.add_argument('--llm_nbatch', type=int, default=1, help='Number of llm batch')

uni_parser.add_argument('--nlayers', type=int, default=5, help='Number of conv layers in network')
uni_parser.add_argument('--d_model', type=int, default=64, help='Number of hidden units.')
uni_parser.add_argument('--align_dim', type=int, default=64, help='Number of mds hidden units.')
uni_parser.add_argument('--q_dim', type=int, default=128, help='Dimension of neuronal state')
uni_parser.add_argument('--n_q', type=int, default=8, help='Number of submodel copies')
uni_parser.add_argument('--n_h', type=int, default=1, help='Number of submodel copies')
uni_parser.add_argument('--sage_aggr', type=str, default='mean', help='GraphSAGE aggregation type')
uni_parser.add_argument('--n_pnode', type=int, default=32, help='Number of submodel copies')
uni_parser.add_argument('--wo_selfloop', action='store_true', default=False)
uni_parser.add_argument('--using_residual', action='store_true', default=False)
uni_parser.add_argument('--agnostic', action='store_true', default=False)

uni_parser.add_argument('--ablation', action='store_true', default=False)
uni_parser.add_argument('--randin', action='store_true', default=False)
uni_parser.add_argument('--deep', action='store_true', default=False)
uni_parser.add_argument('--backbone', type=str, default='GCN', help='Type of dataset')
uni_parser.add_argument('--align_type', type=str, default='mds', help='Type of dataset')
args = uni_parser.parse_args()

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_num