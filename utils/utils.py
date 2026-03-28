import csv
import os
from os import path
import gdown
from functools import partial
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.datasets as GeoData
import torch_geometric.transforms as T
from torch_geometric.data.data import Data
from torch_geometric.loader import (DataLoader, 
                                    GraphSAINTNodeSampler)
from torch_geometric.utils import homophily, index_to_mask, to_undirected, degree, get_laplacian
from ogb.nodeproppred import PygNodePropPredDataset
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import MDS as skMDS

from utils.transform import (IrrgularFeatIdx2OneHotPre, 
                             GetAlignedFeatGraph, GetAlignedFeat,
                             pre_transform_in_memory)
from utils.dataset import YandexDataset
from utils.ncd_dataset import load_nc_dataset
from utils.evaluators import (accuracy, 
                              micro_f1_score, 
                              eval_rocauc)


ROOT = path.dirname(path.abspath(__file__))[:-6] + '/data/'
splits_drive_url = {
    'snap-patents' : '12xbBRqd8mtG_XkNLH8dRRNZJvVM4Pw-N', 
    'pokec' : '1ZhpAiyTNc0cE_hhgyiqxnkKREHK7MK-_', 
}

supported_dataset_list = ['CORA', 'CITESEER', 'PUBMED',
                          "Reddit", "Yelp", "AmazonProducts", "Facebook", "NELL",
                          "twitch-e", "fb100", "arxiv-year", "pokec", "snap-patents", "genius", "twitch-gamer", "wiki",
                          'roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions',
                          "AmazonComputers", "AmazonPhoto", "CoauthorCS", "CoauthorPhysics",
                          "WikiCS", "CHAMELEON", "ogbn-arxiv", "ogbn-proudcts"]
node_dataset_list = ['CORA', 'CITESEER', 'PUBMED'
                     "Reddit", "Yelp", "AmazonProducts", "Facebook", "NELL",
                     "twitch-e", "fb100", "arxiv-year", "pokec", "snap-patents", "genius", "twitch-gamer", "wiki",
                     'roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions',
                     "AmazonComputers", "AmazonPhoto", "CoauthorCS", "CoauthorPhysics",
                     "WikiCS", "CHAMELEON", "ogbn-arxiv", "ogbn-proudcts"]

class UniDataLoader:
    def __init__(self, sampler='random'):
        self.sampler = sampler
        self.saint_batch_size = 100000
        self.dataset = None
        self.label_ratio = 0


    def load_func(self, dataset, spilit_type="public", ngbatch=1, nbatch=1, fold_idx=0):
        print(f"Creating dataloader for {dataset}")
        if dataset in ['CORA', 'CITESEER', 'PUBMED']:
            self.load_citation(dataset, spilit_type, nbatch)
        elif "ogbn" in dataset:
            self.load_ogbn(dataset, nbatch)
        elif dataset == "WikiCS":
            self.load_wikiCS(nbatch, fold_idx)
        elif dataset == "Facebook":
            self.load_facebook(nbatch)
        elif dataset == "NELL":
            self.load_nell(nbatch)
        elif dataset in ["SQUIRREL", "CHAMELEON"]:
            self.load_geomdata("wikinet", dataset, nbatch, fold_idx)
        elif dataset in ["AmazonComputers", "AmazonPhoto"]:
            self.load_pitfall("amazon", dataset[6:], nbatch)
        elif dataset in ["CoauthorCS", "CoauthorPhysics"]:
            self.load_pitfall("coauthor", dataset[8:], nbatch)
        elif dataset == "ACTOR":
            self.load_actor(nbatch, fold_idx)
        elif dataset in ["Reddit", "Yelp", "AmazonProducts"]:
            self.load_w_simpledataset(dataset, nbatch)
        elif dataset in ["twitch-e", "fb100", "arxiv-year", "pokec", "snap-patents", "genius", "twitch-gamer", "wiki"]:
            self.load_nc(dataset, nbatch, fold_idx)
        elif dataset in ['roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions']:
            self.load_yandex(dataset, nbatch, fold_idx)
        else:
            sup_dataset = "\nSupported datasets include: "
            for i in supported_dataset_list:
                sup_dataset += i
                sup_dataset += ", "
            sup_dataset = sup_dataset[:-2]
            raise ValueError("Unsupported type: " + dataset + sup_dataset)


    def load_data(self, dataset='CORA', spilit_type="public", ngbatch=1, nbatch=1, fold_idx=0, running_type="test", out_dim=64, align_type="mds"):
        self.out_dim = out_dim
        self.align_type = align_type
        self.running_type = running_type
        dataset_list = dataset.split('**')
        self.multi_dataset = len(dataset_list) > 1
        train_dataset_list = []
        val_dataset_list = []
        test_dataset_list = []
        self.test_dataset_names = []
        self.test_metrics = []
        nclass_list = []

        for i in range(len(dataset_list)):
            dataset = dataset_list[i]
            self.load_func(dataset, spilit_type, ngbatch, nbatch, fold_idx)
            nclass_list.append(self.nclass)
            if dataset in ["ogbn-products", "pokec", "snap-patents", "Reddit", "AmazonProducts", "Yelp"]:
                batched_dataset_list = [data for _, data in enumerate(self.train_data)]
                if running_type == "test":
                    test_dataset_list.append(DataLoader(dataset=batched_dataset_list, batch_size=1))
                    train_dataset_list.append(DataLoader(dataset=batched_dataset_list, batch_size=1))
                    self.test_dataset_names.append(dataset)
                    self.test_metrics.append(self.metric)
                else:
                    train_dataset_list += batched_dataset_list
                    if running_type == "fine-tune":
                        val_dataset_list += batched_dataset_list
                        test_dataset_list += batched_dataset_list
            else:
                if running_type == "test":
                    test_dataset_list.append(DataLoader(dataset=[self.test_data.dataset[t] \
                                                        for t in range(len(self.test_data.dataset))], 
                                                        batch_size=1))
                    train_dataset_list.append(DataLoader(dataset=[self.train_data.dataset[t] \
                                                        for t in range(len(self.train_data.dataset))], 
                                                        batch_size=1))
                    self.test_dataset_names.append(dataset)
                    self.test_metrics.append(self.metric)
                else:
                    if nbatch > 1 or (ngbatch > 1 and dataset not in node_dataset_list):
                        train_dataset_list += [data for _, data in enumerate(self.train_data)]
                        if running_type == "fine-tune":
                            val_dataset_list += [data for _, data in enumerate(self.val_data)]
                            test_dataset_list += [self.test_data.dataset[t] \
                                            for t in range(len(self.test_data.dataset))]
                    else:
                        train_dataset_list += [self.train_data.dataset[t] \
                                                for t in range(len(self.train_data.dataset))]
                        if running_type == "fine-tune":
                            val_dataset_list += [self.val_data.dataset[t] \
                                                for t in range(len(self.val_data.dataset))]
                            test_dataset_list += [self.test_data.dataset[t] \
                                            for t in range(len(self.test_data.dataset))]
        if running_type == "test":
            self.train_data = train_dataset_list
            self.val_data = val_dataset_list
            self.test_data = test_dataset_list
        else:
            self.train_data = DataLoader(dataset=train_dataset_list, batch_size=1, shuffle=True)
            self.val_data = DataLoader(dataset=val_dataset_list, batch_size=1)
            self.test_data = DataLoader(dataset=test_dataset_list, batch_size=1)
        self.nclass = nclass_list

    
    def generate_splits(self, data, g_split):
        n_nodes = len(data.x)
        train_mask = torch.zeros(n_nodes, dtype=bool)
        valid_mask = torch.zeros(n_nodes, dtype=bool)
        test_mask = torch.zeros(n_nodes, dtype=bool)
        idx = torch.randperm(n_nodes)
        val_num = test_num = int(n_nodes * (1 - g_split) / 2)
        train_mask[idx[val_num + test_num:]] = True
        valid_mask[idx[:val_num]] = True
        test_mask[idx[val_num:val_num + test_num]] = True
        data.train_mask = train_mask
        data.val_mask = valid_mask
        data.test_mask = test_mask
        return data


    def load_pitfall(self, serise, dataset_type, batch_size):
        data_path = ROOT + f"{serise}/"
        pre_transform = T.Compose([])
        if serise == "amazon":
            dataset = GeoData.Amazon(data_path, name=dataset_type, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type), pre_transform=pre_transform)
        elif serise == "coauthor":
            dataset = GeoData.Coauthor(data_path, name=dataset_type, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type), pre_transform=pre_transform)
        data = dataset[0]
        data = self.generate_splits(data, 0.6)
        data.num_classes = dataset.num_classes
        if batch_size > 1:
            print(f"Loading {dataset_type} datasets with full batch")
        self.train_data = DataLoader(dataset=[data], batch_size=1, shuffle=True)
        self.val_data = DataLoader(dataset=[data], batch_size=1)
        self.test_data = DataLoader(dataset=[data], batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.task_type = "single-class"
        self.metric = accuracy 


    def load_yandex(self, dataset_type, batch_size, fold_idx):
        data_path = ROOT + 'yandex/'
        if dataset_type in ["squirrel", "chameleon"]:
            print(dataset_type.title() + " from Yandex")
        dataset = YandexDataset(dataset_type, fold_idx, data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type))
        data = dataset.graph
        # data = classedge_sample(data)
        data.num_classes = dataset.num_targets
        if batch_size > 1:
            print(f"Loading {dataset_type} with full batch")
        self.train_data = DataLoader([data], batch_size=1, num_workers=0)
        self.val_data = DataLoader([data], batch_size=1)
        self.test_data = DataLoader([data], batch_size=1)
        self.nclass = dataset.num_targets
        self.nfeats = data.num_features
        self.nedgefeats = data.num_edge_features
        self.task_type = "single-class"
        if dataset_type in ['minesweeper', 'tolokers', 'questions']:
            self.metric = eval_rocauc
        else:
            self.metric = accuracy


    def load_fixed_splits(self, dataset, sub_dataset):
        """ loads saved fixed splits for dataset
        """
        name = dataset
        if sub_dataset and sub_dataset != 'None':
            name += f'-{sub_dataset}'

        if not os.path.exists(ROOT + f'nc/splits/{name}-splits.npy'):
            assert dataset in splits_drive_url.keys()
            gdown.download(id=splits_drive_url[dataset], \
                           output=ROOT + f'nc/splits/{name}-splits.npy', quiet=False) 
        
        splits_lst = np.load(ROOT + f'nc/splits/{name}-splits.npy', allow_pickle=True)
        for i in range(len(splits_lst)):
            for key in splits_lst[i]:
                if not torch.is_tensor(splits_lst[i][key]):
                    splits_lst[i][key] = torch.as_tensor(splits_lst[i][key])
        return splits_lst


    def load_nc(self, dataset_type, batch_size, fold_idx):
        data_path = ROOT + 'nc/'
        data, sub_dataname = load_nc_dataset(dataset_type, data_path)
        data = Data(data.graph["node_feat"], data.graph["edge_index"], data.graph["edge_feat"], data.label)
        
        if self.out_dim > 0:
            file_path = f"{ROOT}/nc/{dataset_type}-{self.align_type}-{str(self.out_dim)}.pt"
            if os.path.exists(file_path):
                if self.align_type == "mds":
                    data.mds = torch.load(file_path)
                else:
                    data.x = torch.load(file_path)
                print("loading existed file")
            else:
                print(f"computing {self.align_type}...")
                if self.align_type == "mds":
                    messages = data.x
                    messages = (messages - messages.min()) / (messages.max() - messages.min())
                    n, d_in = messages.shape[-2:]
                    m_mean = messages.mean(-2, keepdim=True)
                    m_var = messages.var(-2, keepdim=True)
                    messages = (messages - m_mean) / torch.sqrt(m_var + 1e-5)
                    mds = skMDS(n_components=self.out_dim, normalized_stress="warn")
                    messages_mds = mds.fit_transform(messages.view(-1, d_in).T.numpy())
                    messages_mds = torch.tensor(messages_mds, device=messages.device, 
                                                dtype=data.x.dtype).unflatten(dim=0, sizes=(-1, d_in))
                    data.mds = messages_mds
                    torch.save(messages_mds, file_path)
                print(f"{self.align_type} computing finished...")
        
        split_idx_lst = self.load_fixed_splits(dataset_type, sub_dataname)
        data.train_mask = index_to_mask(split_idx_lst[fold_idx]['train'], data.num_nodes)
        data.val_mask = index_to_mask(split_idx_lst[fold_idx]['valid'], data.num_nodes)
        data.test_mask = index_to_mask(split_idx_lst[fold_idx]['test'], data.num_nodes)
        if data.y.min() < 0:
            data.mask = torch.gt(data.y, -1)
        data.num_classes = data.y.max().item() + 1
        if batch_size > 1 or dataset_type in ["pokec", "snap-patents"]:
            self.train_data = GraphSAINTNodeSampler(data, 
                                                    batch_size=self.saint_batch_size, 
                                                    num_steps=2, num_workers=0)
        else:
            self.train_data = DataLoader([data], batch_size=1)
        if dataset_type in ["pokec", "snap-patents"]:
            self.val_data, self.test_data = None, None
        else:
            self.val_data = DataLoader([data], batch_size=1)
            self.test_data = DataLoader([data], batch_size=1)
        self.nclass = data.y.max().item() + 1
        self.nfeats = data.num_features
        self.nedgefeats = data.num_edge_features
        self.task_type = "single-class"
        if dataset_type in ['genius']:
            self.metric = eval_rocauc
        else:
            self.metric = accuracy


    def random_disassortative_splits(self, labels):
        # * 0.6 labels for training
        # * 0.2 labels for validation
        # * 0.2 labels for testing
        num_classes = labels.max() + 1
        num_classes = num_classes.numpy()
        indices = []
        for i in range(num_classes):
            index = torch.nonzero((labels == i)).view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)
        percls_trn = int(round(0.6 * (labels.size()[0] / num_classes)))
        val_lb = int(round(0.2 * labels.size()[0]))
        train_index = torch.cat([i[:percls_trn] for i in indices], dim=0)

        rest_index = torch.cat([i[percls_trn:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]

        train_mask = index_to_mask(train_index, size=labels.size()[0])
        val_mask = index_to_mask(rest_index[:val_lb], size=labels.size()[0])
        test_mask = index_to_mask(rest_index[val_lb:], size=labels.size()[0])

        return train_mask, val_mask, test_mask


    def load_geomdata(self, serise, dataset_type, batch_size, fold_idx):
        data_path = ROOT + f'{serise}/'
        dataset = GeoData.WikipediaNetwork(data_path, name=dataset_type, geom_gcn_preprocess=True, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type))
        dataset._data.train_mask = dataset._data.train_mask[:, fold_idx]
        dataset._data.val_mask = dataset._data.val_mask[:, fold_idx]
        dataset._data.test_mask = dataset._data.test_mask[:, fold_idx]
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1:
            print(f"Loading {dataset_type} with full batch")
        self.train_data = DataLoader(dataset, batch_size=1)
        self.val_data = DataLoader(dataset, batch_size=1)
        self.test_data = DataLoader(dataset, batch_size=1)
        
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"


    def load_w_simpledataset(self, dataset_type, batch_size):
        data_path = ROOT + f"{dataset_type.lower()}/"
        pre_transform = T.Compose([])
        exec(f"mydataset = GeoData.{dataset_type}(data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type), pre_transform=pre_transform)")
        dataset = locals()['mydataset']
        sample_size = {"Reddit": 10000,
                       "AmazonProducts": 10000,
                       "Yelp": 10000}
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1 or dataset_type in ["Reddit", "AmazonProducts", "Yelp"]:
            self.train_data = GraphSAINTNodeSampler(dataset[0], 
                                                    batch_size=min(sample_size[dataset_type], self.saint_batch_size), 
                                                    num_steps=batch_size, num_workers=0)
        else:
            self.train_data = DataLoader(dataset, batch_size=1)
        if dataset_type in ["Reddit"]:
            self.val_data, self.test_data = None, None
        else:
            self.val_data = DataLoader(dataset, batch_size=1)
            self.test_data = DataLoader(dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        if dataset_type in ["AmazonProducts", "Yelp"]:
            self.task_type = "multi-class"
            self.metric = micro_f1_score 
        else:
            self.task_type = "single-class"
            self.metric = accuracy 


    def load_actor(self, batch_size, fold_idx):
        data_path = ROOT + 'actor/'
        dataset = GeoData.Actor(data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, "actor"))
        dataset._data.train_mask = dataset._data.train_mask[:, fold_idx]
        dataset._data.val_mask = dataset._data.val_mask[:, fold_idx]
        dataset._data.test_mask = dataset._data.test_mask[:, fold_idx]
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1:
            print("Loading Actor with full batch")
        self.train_data = DataLoader(dataset, batch_size=1)
        self.val_data = DataLoader(dataset, batch_size=1)
        self.test_data = DataLoader(dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"


    def load_wikiCS(self, batch_size, fold_idx):
        data_path = ROOT + 'wikics/'
        dataset = GeoData.WikiCS(root=data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, "wikics"))
        dataset._data.train_mask = dataset._data.train_mask[:, fold_idx]
        dataset._data.val_mask = dataset._data.val_mask[:, fold_idx]
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1:
            print("Loading WikiCS with full batch")
        self.train_data = DataLoader(dataset=dataset, batch_size=1)
        self.val_data = DataLoader(dataset=dataset, batch_size=1)
        self.test_data = DataLoader(dataset=dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"


    def __set_dataset_attr(self, dataset, name, value, size):
        dataset._data_list = None
        dataset._data[name] = value
        if dataset.slices is not None:
            dataset.slices[name] = torch.tensor([0, size], dtype=torch.long)


    def load_ogbn(self, dataset_type, batch_size):
        data_path = ROOT + 'ogb/'
        if dataset_type == "ogbn-proteins":
            pre_transform = T.Compose([IrrgularFeatIdx2OneHotPre()])
        else:
            pre_transform = T.Compose([])
        dataset = PygNodePropPredDataset(name=dataset_type, root=data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type), pre_transform=pre_transform)
        
        split_idx = dataset.get_idx_split()
        split_names = ['train_mask', 'val_mask', 'test_mask']
        for i, key in enumerate(split_idx.keys()):
            mask = index_to_mask(split_idx[key], dataset._data.num_nodes)
            self.__set_dataset_attr(dataset, split_names[i], mask, dataset._data.num_nodes)
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1 or dataset_type in ["ogbn-products"]:
            self.train_data = GraphSAINTNodeSampler(dataset[0], batch_size=self.saint_batch_size, num_steps=2, num_workers=0)
        else:
            self.train_data = DataLoader(dataset, batch_size=1)
        if dataset_type in ["ogbn-products"]:
            self.val_data, self.test_data = None, None
        else:
            self.val_data = DataLoader(dataset, batch_size=1)
            self.test_data = DataLoader(dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"
        if dataset_type == "ogbn-proteins":
            self.task_type = "multi-class"
            self.metric = eval_rocauc
            self.nclass = dataset.num_tasks


    def load_nell(self, batch_size=1):
        data_path = ROOT + 'nell/'
        pre_transform = T.Compose([])
        dataset = GeoData.NELL(root=data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, "nell"), pre_transform=pre_transform)
        dataset._data.num_classes = dataset._data.y.max() + 1
        x = dataset[0].x.to_dense()
        mask = x.sum(0) > 1
        dataset._data.x = x[:, mask]
        if batch_size > 1:
            print("Loading Nell with full batch")
        self.train_data = DataLoader(dataset=dataset, batch_size=1)
        self.val_data = DataLoader(dataset=dataset, batch_size=1)
        self.test_data = DataLoader(dataset=dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"
        self.num_node = dataset[0].x.shape[0]


    def load_facebook(self, batch_size=1):
        data_path = ROOT + 'facebook/'
        pre_transform = T.Compose([])
        dataset = GeoData.FacebookPagePage(root=data_path, transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, "facebook"), pre_transform=pre_transform)
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1:
            print("Loading Facebook with full batch")
        self.train_data = DataLoader(dataset=dataset, batch_size=1)
        self.val_data = DataLoader(dataset=dataset, batch_size=1)
        self.test_data = DataLoader(dataset=dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"
        self.num_node = dataset[0].x.shape[0]


    def load_citation(self, dataset_type='CORA', spilit_type='public', batch_size=1):
        """
        Load Citation Networks Datasets.
        """
        data_path = ROOT + 'citation/'
        pre_transform = T.Compose([])
        dataset = GeoData.Planetoid(root=data_path, split=spilit_type, name=dataset_type.capitalize(), transform=GetAlignedFeat(self.out_dim, self.align_type, data_path, dataset_type), pre_transform=pre_transform)
        dataset._data.num_classes = dataset.num_classes
        if batch_size > 1:
            print("Loading Planetoid datasets with full batch")
        self.train_data = DataLoader(dataset=dataset, batch_size=1)
        self.val_data = DataLoader(dataset=dataset, batch_size=1)
        self.test_data = DataLoader(dataset=dataset, batch_size=1)
        self.nclass = dataset.num_classes
        self.nfeats = dataset.num_node_features
        self.nedgefeats = dataset.num_edge_features
        self.metric = accuracy
        self.task_type = "single-class"
        self.num_node = dataset[0].x.shape[0]



def get_n_params(model):
    pp = 0
    for p in list(model.parameters()):
        nn = 1
        if not p.requires_grad:
            continue
        for s in list(p.size()):
            nn = nn * s
        pp += nn
    return pp



def output_hetero(perm, output, labels):
    preds = output.max(1)[1].type_as(labels)
    h = []
    for i in range(perm.shape[0]):
        index = perm[i, :, :].to_sparse().indices()
        h.append(homophily(index, preds))
    print(h)



def label_hist(labels):
    hist_bin = labels.type(torch.float32).histc(min=0, max=labels.max().item() + 1, bins=labels.max().item() + 1)
    print(hist_bin / hist_bin.sum())


from torch_geometric.utils import to_torch_coo_tensor
def get_degree(data):
    adj = to_torch_coo_tensor(data.edge_index)
    deg = torch.sparse.sum(adj, dim=1).to_dense()
    print(deg.mean())