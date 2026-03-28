import os
import numpy as np
import torch

from torch_geometric.utils import one_hot, scatter, degree
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_geometric.transforms import BaseTransform
from tqdm import tqdm
from sklearn.manifold import MDS as skMDS

class SpectralDesign(object):   

    def __init__(self,nmax=0,recfield=1,dv=5,nfreq=5,adddegree=False,laplacien=True,addadj=False,vmax=None):
        # receptive field. 0: adj, 1; adj+I, n: n-hop area 
        self.recfield=recfield  
        # b parameter
        self.dv=dv
        # number of sampled point of spectrum
        self.nfreq=  nfreq
        # if degree is added to node feature
        self.adddegree=adddegree
        # use laplacian or adjacency for spectrum
        self.laplacien=laplacien
        # add adjacecny as edge feature
        self.addadj=addadj
        # use given max eigenvalue
        self.vmax=vmax

        # max node for PPGN algorithm, set 0 if you do not use PPGN
        self.nmax=nmax    

    def __call__(self, data):

        n = data.x.shape[0]     
        nf = data.x.shape[1]  


        data.x = data.x.type(torch.float32)  
               
        nsup = self.nfreq + 1
        if self.addadj:
            nsup += 1
            
        A = np.zeros((n, n), dtype=np.float32)
        SP = np.zeros((nsup, n, n), dtype=np.float32) 
        A[data.edge_index[0], data.edge_index[1]] = 1
        
        if self.adddegree:
            data.x = torch.cat([data.x, torch.tensor(A.sum(0)).unsqueeze(-1)], 1)

        # calculate receptive field. 0: adj, 1; adj+I, n: n-hop area
        if self.recfield == 0:
            M = A
        else:
            M = (A + np.eye(n))
            for i in range(1, self.recfield):
                M = M.dot(M) 

        M = (M>0)

        
        d = A.sum(axis=0) 
        # normalized Laplacian matrix.
        dis=1/np.sqrt(d)
        dis[np.isinf(dis)]=0
        dis[np.isnan(dis)]=0
        D=np.diag(dis)
        nL=np.eye(D.shape[0])-(A.dot(D)).T.dot(D)
        V,U = np.linalg.eigh(nL) 
        V[V<0]=0
        # keep maximum eigenvalue for Chebnet if it is needed
        data.lmax = V.max().astype(np.float32)

        if not self.laplacien:        
            V,U = np.linalg.eigh(A)

        # design convolution supports
        vmax = self.vmax
        if vmax is None:
            vmax = V.max()

        freqcenter=np.linspace(V.min(),vmax,self.nfreq)
        
        # design convolution supports (aka edge features)         
        for i in range(0,len(freqcenter)): 
            SP[i,:,:] = M* (U.dot(np.diag(np.exp(-(self.dv*(V-freqcenter[i])**2))).dot(U.T))) 
        # add identity
        SP[len(freqcenter),:,:] = np.eye(n)
        # add adjacency if it is desired
        if self.addadj:
            SP[len(freqcenter)+1,:,:] = A
           
        # set convolution support weigths as an edge feature
        E = np.where(M > 0)
        data.edge_index2 = torch.Tensor(np.vstack((E[0], E[1]))).type(torch.int64)
        data.edge_attr2 = torch.Tensor(SP[:, E[0], E[1]].T).type(torch.float32)  
        return data


class FeatIdx2OneHotPre(BaseTransform):
    def __init__(self, num_classes=None) -> None:
        self.num_classes = num_classes
    
    def __call__(self, data):
        if data.x is None:
            features = data.node_species
        else:
            features = data.x
        if self.num_classes is None:
            self.num_classes = len(features.unique())
        data.x = one_hot(features.view(-1), num_classes=self.num_classes)
        data.num_features = self.num_classes
        data.num_node_features = self.num_classes
        return data


class IrrgularFeatIdx2OneHotPre(BaseTransform):
    def __init__(self, num_classes=None) -> None:
        self.num_classes = num_classes
    
    def __call__(self, data):
        if data.x is None:
            features = data.node_species
        else:
            features = data.x
        ids = features.unique()
        if self.num_classes is None:
            self.num_classes = len(ids)
        id_dict = dict(list(zip(ids.numpy(), np.arange(self.num_classes))))
        one_hot_encoding = torch.zeros((features.shape[0], self.num_classes))
        for i, u in enumerate(features):
            if id_dict[u.item()] == 4:
                pass
            else:
                one_hot_encoding[i][id_dict[u.item()]] = 1
        data.x = one_hot_encoding
        data.num_features = self.num_classes
        data.num_node_features = self.num_classes
        return data


class EdgeIdx2OneHotPre(BaseTransform):
    def __init__(self, num_classes) -> None:
        self.num_classes = num_classes
    
    def __call__(self, data):
        data.edge_attr = one_hot(data.edge_attr, num_classes=self.num_classes)
        data.num_edge_features = self.num_classes
        return data


class ConcatCoordAndPixel(BaseTransform):
    def __call__(self, data):
        if 'laplacian_eigenvector_pe' in data.keys:
            pe = data.laplacian_eigenvector_pe
        elif 'random_walk_pe' in data.keys:
            pe = data.random_walk_pe
        elif 'pos' in data.keys:
            pe = data.pos
        data.x = torch.concat((data.x, pe), -1)
        return data


class AddNormDeg(BaseTransform):
    def __call__(self, data):
        edge_weight = torch.ones(data.edge_index.size(1), device=data.edge_index.device)
        row, col = data.edge_index[0], data.edge_index[1]
        deg = scatter(edge_weight, row, 0, dim_size=maybe_num_nodes(data.edge_index), reduce='sum')
        deg = deg / deg.max()
        data.x = torch.concat((data.x, deg.unsqueeze(1)), -1)
        return data


class AddDeg(BaseTransform):
    def __call__(self, data):
        row, col = data.edge_index[0], data.edge_index[1]
        deg = degree(row)
        if data.x is None:
            data.x = deg.unsqueeze(1)
        else:
            data.x = torch.concat((data.x, deg.unsqueeze(1)), -1)
        return data


class AddOneHotDeg(BaseTransform):
    def __call__(self, data):
        row, col = data.edge_index[0], data.edge_index[1]
        deg = degree(row)
        deg = one_hot(deg.type(torch.int64), num_classes=int(deg.max() + 1))
        if data.x is None:
            data.x = deg
        else:
            data.x = torch.concat((data.x, deg.unsqueeze(1)), -1)
        return data


class AddCoord(BaseTransform):
    def __call__(self, data):
        data.pos = data.x[:, -2:]
        return data


class AddNormCoord(BaseTransform):
    def __call__(self, data):
        data.pos = data.x[:, -2:]
        return data


class NormalizeCoord(BaseTransform):
    def __call__(self, data):
        data.x[:, -2] = data.x[:, -2] / data.x[:, -2].max()
        data.x[:, -1] = data.x[:, -1] / data.x[:, -1].max()
        return data


class LabelRename(BaseTransform):
    def __call__(self, data):
        data.y = data.edge_label.type(torch.float32)
        return data


import os
from torch_geometric.utils import get_laplacian
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
class GetAlignedFeat(BaseTransform):
    def __init__(self, out_dim, align_type, root, dataset_type) -> None:
        self.out_dim = out_dim
        self.align_type = align_type
        self.dataset_type = dataset_type
        self.root = f"{root}{dataset_type}-{align_type}-{str(out_dim)}.pt"
        if os.path.exists(self.root):
            print("loading existed file")
        elif self.out_dim <= 0:
            print("dimension less than 1, quiting aligned feature computation")
        else:
            print(f"computing {self.align_type}...")

    def __call__(self, data):
        if os.path.exists(self.root):
            if self.align_type == "mds":
                data.mds = torch.load(self.root)
            else:
                data.x = torch.load(self.root)
            # print("loading existed file")
        elif self.out_dim <= 0:
            # print("dimension less than 1, quiting aligned feature computation")
            pass
        else:
            # print(f"computing {self.align_type}...")
            if self.align_type == "svd":
                if data.x.shape[-1] < self.out_dim:
                    padding = torch.zeros(data.x.shape[0], self.out_dim - data.x.shape[-1])
                    data.x = torch.cat((data.x, padding), dim=-1)
                U, S, _ = torch.linalg.svd(data.x)
                data.x = torch.mm(U[:, :self.out_dim],
                                torch.diag(S[:self.out_dim]))
                torch.save(data.x, self.root)
            elif self.align_type == "lap":
                n = data.num_nodes
                edge_index, edge_weight = get_laplacian(data.edge_index, normalization="sym", num_nodes=n)
                row, col = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
                L = csr_matrix((edge_weight.cpu().numpy(), (row, col)), shape=(n, n))
                k = min(self.out_dim, L.shape[0] - 2)
                _, eigvecs = eigs(L, k=k, which='SM', ncv=min(20 + 2 * k, L.shape[0]), tol=1e-3, maxiter=1000)
                eigvecs = torch.tensor(eigvecs.real)
                if k < self.out_dim:
                    eigvecs = torch.concat([eigvecs, torch.zeros(eigvecs.shape[0], self.out_dim - k + 2)], dim=-1)
                data.x = eigvecs
                torch.save(data.x, self.root)
            elif self.align_type == "mds":
                messages = data.x
                if isinstance(messages, SparseTensor):
                    messages = messages.to_dense()
                if self.dataset_type == "nell":
                    mask = messages.sum(0) > 1
                    messages = messages[:, mask]
                messages = (messages - messages.min()) / (messages.max() - messages.min())
                n, d_in = messages.shape[-2:]
                m_mean = messages.mean(-2, keepdim=True)
                m_var = messages.var(-2, keepdim=True)
                messages = (messages - m_mean) / torch.sqrt(m_var + 1e-5)
                mds = skMDS(n_components=self.out_dim, normalized_stress="warn")
                messages_mds = mds.fit_transform(messages.view(-1, d_in).T.numpy())
                messages_mds = torch.tensor(messages_mds, device=messages.device, 
                                            dtype=messages.dtype).unflatten(dim=0, sizes=(-1, d_in))
                data.mds = messages_mds
                torch.save(messages_mds, self.root)
            print(f"{self.align_type} computing finished...")
        return data



class GetAlignedFeatGraph(BaseTransform):
    def __init__(self, out_dim, align_type, root, dataset_type, mylen) -> None:
        self.out_dim = out_dim
        self.align_type = align_type
        self.dataset_type = dataset_type
        self.root = f"{root}{dataset_type}/idx"
        self.tqdm = tqdm(unit='graph', total=mylen)

    def __call__(self, data):
        if "graph_index" not in data.keys:
            print("Error transform fucntion, graph index required for cache loading.")
        else:
            root = f"{self.root}/{str(data.graph_index.item())}-{self.align_type}-{str(self.out_dim)}.pt"
            if os.path.exists(root):
                if self.align_type == "mds":
                    data.mds = torch.load(root)
                else:
                    data.x = torch.load(root)
                self.tqdm.set_description("loading existed file")
            elif self.out_dim <= 0:
                self.tqdm.set_description("dimension less than 1, quiting aligned feature computation")
            else:
                if not os.path.exists(self.root):
                    os.mkdir(self.root)
                self.tqdm.set_description(f"computing {self.align_type}...")
                if self.align_type == "mds":
                    messages = data.x
                    if isinstance(messages, SparseTensor):
                        messages = messages.to_dense()
                    if self.dataset_type == "nell":
                        mask = messages.sum(0) > 1
                        messages = messages[:, mask]
                    messages = (messages - messages.min()) / (messages.max() - messages.min())
                    n, d_in = messages.shape[-2:]
                    m_mean = messages.mean(-2, keepdim=True)
                    m_var = messages.var(-2, keepdim=True)
                    messages = (messages - m_mean) / torch.sqrt(m_var + 1e-5)
                    mds = skMDS(n_components=self.out_dim, normalized_stress="warn")
                    messages_mds = mds.fit_transform(messages.view(-1, d_in).T.numpy())
                    messages_mds = torch.tensor(messages_mds, device=messages.device, 
                                                dtype=messages.dtype).unflatten(dim=0, sizes=(-1, d_in))
                    data.mds = messages_mds
                    torch.save(messages_mds, root)
        self.tqdm.update(1)
        return data


from tqdm import tqdm
def set_graph_index(dataset):
    data_list = []
    with tqdm(unit='graph', total=len(dataset)) as tqdm_t:
        for idx in range(len(dataset)):
            data = dataset.get(idx)
            data.graph_index = idx
            tqdm_t.update(1)
            data_list.append(data)
    dataset.data, dataset.slices = dataset.collate(data_list)
    return dataset



from torch_sparse import SparseTensor
class MDS(BaseTransform):
    def __init__(self, mds_dim, root, dataset_type) -> None:
        self.mds_dim = mds_dim
        self.dataset_type = dataset_type
        self.root = f"{root}{dataset_type}-mds-{str(mds_dim)}.pt"

    def __call__(self, data):
        if self.mds_dim > 0:
            if os.path.exists(self.root):
                data.mds = torch.load(self.root)
            else:
                messages = data.x
                if isinstance(messages, SparseTensor):
                    messages = messages.to_dense()
                if self.dataset_type == "nell":
                    mask = messages.sum(0) > 1
                    messages = messages[:, mask]
                messages = (messages - messages.min()) / (messages.max() - messages.min())
                n, d_in = messages.shape[-2:]
                m_mean = messages.mean(-2, keepdim=True)
                m_var = messages.var(-2, keepdim=True)
                messages = (messages - m_mean) / torch.sqrt(m_var + 1e-5)
                mds = skMDS(n_components=self.mds_dim, normalized_stress="warn")
                messages_mds = mds.fit_transform(messages.view(-1, d_in).T.numpy())
                messages_mds = torch.tensor(messages_mds, device=messages.device, 
                                            dtype=messages.dtype).unflatten(dim=0, sizes=(-1, d_in))
                data.mds = messages_mds
                torch.save(messages_mds, self.root)
        return data
    

def classedge_sample(data, mask=None, split_name=None):
    labels = data.y.view(data.y.numel())
    labels = labels[mask] if mask is not None else labels
    split_name = "" if split_name is None else split_name + "_"
    nclass = labels.max() + 1
    indices = torch.arange(labels.numel())
    class_indices_list = []
    pos_edge = []
    neg_edge = []
    for i in range(nclass):
        class_mask = labels == i
        if class_mask.sum() == 0:
            continue
        class_indices = indices[class_mask]
        class_indices_list.append(class_indices)
        class_num = class_indices.numel()
        edge_in_mask = torch.rand(class_num) < 1
        edge_in = class_indices[edge_in_mask]
        edge_out_mask = torch.randperm(class_num)[:edge_in.numel()]
        edge_out = class_indices[edge_out_mask]
        neg_edge.append(torch.stack((edge_in, edge_out), 0))
    neg_edge = torch.concat(neg_edge, -1) if len(neg_edge) > 0 else torch.tensor([])
    for i in range(len(class_indices_list)):
        for j in range(i):
            class_indices_in = class_indices_list[i]
            class_indices_out = class_indices_list[j]
            edge_in_mask = torch.rand(class_indices_in.numel()) < 0.5
            edge_in = class_indices_in[edge_in_mask]
            if edge_in.numel() > class_indices_out.numel():
                edge_in = edge_in[:class_indices_out.numel()]
            edge_out_mask = torch.randperm(class_indices_out.numel())[:edge_in.numel()]
            edge_out = class_indices_out[edge_out_mask]
            if edge_in.numel() == 0:
                continue
            pos_edge.append(torch.stack((edge_in, edge_out), 0))
    pos_edge = torch.concat(pos_edge, -1) if len(pos_edge) > 0 else torch.tensor([])
    labels = torch.concat((torch.zeros(neg_edge.shape[-1]), torch.ones(pos_edge.shape[-1])))
    data[f"{split_name}label_edge_x"] = torch.concat((neg_edge, pos_edge), -1).T
    data[f"{split_name}label_edge_y"] = labels
    return data


def classedge_sample_all_split(data, train_mask, val_mask, test_mask):
    data = classedge_sample(data, train_mask, "train")
    data = classedge_sample(data, val_mask, "val")
    data = classedge_sample(data, test_mask, "test")
    return data


def is_labeled_mask(data):
    data.mask = data.y == data.y
    return data



def add_num_classes(data, num_classes):
    data.num_classes = num_classes
    return data



def pre_transform_in_memory(dataset, transform_func, show_progress=False):
    """Pre-transform already loaded PyG dataset object.

    Apply transform function to a loaded PyG dataset object so that
    the transformed result is persistent for the lifespan of the object.
    This means the result is not saved to disk, as what PyG's `pre_transform`
    would do, but also the transform is applied only once and not at each
    data access as what PyG's `transform` hook does.

    Implementation is based on torch_geometric.data.in_memory_dataset.copy

    Args:
        dataset: PyG dataset object to modify
        transform_func: transformation function to apply to each data example
        show_progress: show tqdm progress bar
    """
    if transform_func is None:
        return dataset

    data_list = [transform_func(dataset.get(i))
                 for i in tqdm(range(len(dataset)),
                               disable=not show_progress,
                               mininterval=10,
                               miniters=len(dataset)//20)]
    data_list = list(filter(None, data_list))

    dataset._indices = None
    dataset.data, dataset.slices = dataset.collate(data_list)
    return dataset