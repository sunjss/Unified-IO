import numpy as np
import torch
from torch_geometric.data.data import Data
from torch_geometric.utils import to_undirected


class YandexDataset:
    def __init__(self, name, fold_idx, root_path, device='cpu', transform=None):
        data = np.load(root_path + f'{name.replace("-", "_")}.npz')
        node_features = torch.tensor(data['node_features'])
        labels = torch.tensor(data['node_labels'])
        edges = torch.tensor(data['edges']).T
        if name not in ['squirrel-directed', 'squirrel-filtered-directed', 'chameleon-directed', 'chameleon-filtered-directed']:
            edges = to_undirected(edges)

        num_classes = len(labels.unique())
        num_targets = num_classes

        train_masks = torch.tensor(data['train_masks'])
        val_masks = torch.tensor(data['val_masks'])
        test_masks = torch.tensor(data['test_masks'])

        self.graph = Data(node_features, edges, y=labels)
        if transform is not None:
            self.graph = transform(self.graph)
        print("Using fold ", fold_idx)
        self.graph.train_mask = train_masks[fold_idx]
        self.graph.val_mask = val_masks[fold_idx]
        self.graph.test_mask = test_masks[fold_idx]

        self.name = name
        self.device = device

        self.num_targets = num_targets
