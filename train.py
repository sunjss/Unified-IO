from training_setting import args
import torch
import random
import numpy as np
if args.backbone == "N2":
    args.d_model = args.q_dim
print(f"running on GPU{args.cuda_num}")
print(f"Using backbone {args.backbone}")
print(f"layer: {args.nlayers}; n_pnode: {args.n_pnode}; dropout: {args.dropout}")
print(f"q_dim: {args.q_dim}; n_copies: {args.n_q}; hidden: {args.d_model}")
args.cuda = not args.no_cuda and torch.cuda.is_available()
args.patience = args.epochs if args.patience == -1 else args.patience
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True


from utils.utils import UniDataLoader, get_n_params
from utils.loss import LossWraper
from model.modules import N2Class, GNNZoo

import os
import shutil
from tqdm import tqdm

import torch.backends
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch


dataset_list = ['CORA', 'CITESEER', 'PUBMED', 'WikiCS', "ogbn-arxiv", "ogbn-proteins", "ogbn-products",
                "AmazonComputers", "AmazonPhoto", "CoauthorCS", "CoauthorPhysics",
                'roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions', 
                "Reddit", "Yelp", "AmazonProducts", "Facebook", "NELL",
                "twitch-e", "fb100", "arxiv-year", "pokec", "snap-patents", "genius", "twitch-gamer", "wiki",
                "ACTOR", "SQUIRREL", "CHAMELEON"]
def lambda_lr(s):
    s += 1
    if s < args.warmup * args.nbatch:
        return float(s) / float(args.warmup * args.nbatch)
    return max(args.lr_lb, args.lr_step ** (s - args.warmup * args.nbatch))


def model_init(dataset):
    global nfeats
    pre_encoder = None
    pos_encoder = None
    dataset = dataset.split("**")[0]
    Backbone = N2Class if args.backbone == "N2" else GNNZoo
    model = Backbone(T=args.nlayers,
                d_in=nfeats,
                d_ein=nedgefeats,
                d_model=args.d_model,
                nclass=nclass[-1], 
                q_dim=args.q_dim,
                mds_dim=args.align_dim if args.align_type == "mds" else 0,
                n_q=args.n_q,
                n_pnode=args.n_pnode,
                nh=args.n_h,
                sage_aggr=args.sage_aggr,
                backbone=args.backbone,
                task_type=task_type,
                randin=args.randin,
                dropout=0,
                self_loop=~args.wo_selfloop,
                using_residual=args.using_residual,
                pre_encoder=pre_encoder,
                pos_encoder=pos_encoder)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    loss_func = LossWraper()
    if args.cuda:
        model.cuda()
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model, optimizer, loss_func



def get_param_dict(model):
    return {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}


def subtract_param_dict(param_dict1, param_dict2):
    return {name: param_dict1[name] - param_dict2[name] for name in param_dict1}


def add_to_param_sums(param_sums, param_deltas):
    for name in param_deltas:
        param_sums[name] += param_deltas[name]


def restore_param_dict(model, param_dict):
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data.copy_(param_dict[name])


def average_param_sums(param_sums, count):
    return {name: param_sums[name] / count for name in param_sums}


def apply_update_to_model(model, update_dict, lr=1.0):
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data -= lr * update_dict[name]


from collections import defaultdict
def model_train(model, optimizer, scheduler):
    model.train()
    global timelistio, timelistgnn
    torch.autograd.set_detect_anomaly(True)
    running_loss = .0
    div = .0
    it = -1
    param_update_sums = defaultdict(lambda: 0)
    old_params = get_param_dict(model)
    for it, data in enumerate(train_data):
        optimizer.zero_grad()
        if isinstance(data, list):
            labels = [d.y for d in data]
            labels = torch.cat(labels).squeeze(-1)
            data = Batch.from_data_list(data)
        else:
            labels = data.y.squeeze(-1)
        if args.cuda:
            labels = labels.cuda()
            data = data.cuda()
        if labels.ndim < 1:
            labels = labels.view(-1)
        isgraph = labels.shape[0] < data.x.shape[0]
        if "mask" in data.keys:
            labels = labels[data.mask]
        multi_label_flag = labels.ndim > 1
        nc = data.num_classes[0]
        if isinstance(nc, torch.Tensor):
            nc = nc.item()
        if not multi_label_flag:
            labels = labels.type(torch.long) * 2
            nc = nc * 2 - 1
        nc = labels.shape[-1] * 2 if multi_label_flag else nc
        output = model(data, nc, multi_label_flag, isgraph=isgraph)
        if "mask" in data.keys:
            output = output[data.mask]
        if args.dataset in dataset_list:  # mask is not supported for multi-dataset
            train_mask = data.train_mask if "mask" not in data.keys else data.train_mask[data.mask]
            output, labels = output[train_mask].squeeze(-1), labels[train_mask]
        loss_train = loss_func(output, labels, nc=nc)
        timelistio.append([model.io_time])
        timelistgnn.append([model.gnn_time])
        loss_train.backward()
        optimizer.step()
        scheduler.step()
        new_params = get_param_dict(model)
        delta_params = subtract_param_dict(new_params, old_params)
        restore_param_dict(model, old_params)
        add_to_param_sums(param_update_sums, delta_params)
        running_loss += loss_train.data.item()
        div += 1
        tqdm_t.set_description('lr %.4e, %d/%d %.4e' %
                            (scheduler.get_last_lr()[0],
                            it, len(train_data),
                            running_loss / div) +\
                            val_des + sum_des)
        writer.add_scalar('data/train_loss', running_loss / div, epoch * len(train_data) + it)
    avg_update = average_param_sums(param_update_sums, div)
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.grad = avg_update[name]
    optimizer.step()
    if len(train_data) > 1:
        writer.add_scalar('data/epoch_train_loss', running_loss / div, epoch)
    return running_loss / div



def model_val(model):
    # Evaluate validation set performance separately,
    # deactivates dropout during validation run.
    model.eval()
    running_loss = .0
    div = .0
    it = -1
    with torch.no_grad():
        for it, data in enumerate(val_data):
            if isinstance(data, list):
                labels = [d.y for d in data]
                labels = torch.cat(labels)
                data = Batch.from_data_list(data)
            else:
                labels = data.y
            if args.cuda:
                labels = labels.cuda()
                data = data.cuda()

            labels = labels.type(torch.long).squeeze(-1)
            if labels.ndim < 1:
                labels = labels.view(-1)
            multi_label_flag = labels.ndim > 1
            nc = labels.shape[-1] * 2 if multi_label_flag else data.num_classes[0]
            if isinstance(nc, torch.Tensor):
                nc = nc.item()
            output = model(data, nc, multi_label_flag, isgraph=labels.shape[0] < data.x.shape[0])

            if "mask" in data.keys:
                labels, output = labels[data.mask], output[data.mask]
            if args.dataset in dataset_list:
                val_mask = data.val_mask if "mask" not in data.keys else data.val_mask[data.mask]
                if val_mask.ndim > 1:
                    val_mask = val_mask[:, 0]
                output, labels = output[val_mask].squeeze(-1), labels[val_mask]

            loss_val = loss_func(output, labels, nc=nc)
            running_loss += loss_val.data.item()
            div += 1 # output.shape[0] if task_type == "reg" else 1
            tqdm_t.set_description('lr %.4e' % (scheduler.get_last_lr()[0]) + \
                                    train_des + ', val %d/%d %f' % 
                                    (it, len(val_data), running_loss / div)+ \
                                    sum_des)
            writer.add_scalar('data/val_loss', running_loss / div, epoch * len(val_data) + it)
    if len(val_data) > 1:
        writer.add_scalar('data/epoch_val_loss', running_loss / div, epoch)
    return running_loss / div


def model_test(model):
    model.eval()
    avg_acc = 0
    for ind, test_data in enumerate(test_data_list):
        running_loss = .0
        acc = .0
        div = .0
        out_ls = []
        label_ls = []
        test_dataset_name = test_dataset_names[ind]
        metric = test_metrics[ind]
        with torch.no_grad():
            for it, data in enumerate(test_train_data[ind]):
                if isinstance(data, list):
                    labels = [d.y for d in data]
                    labels = torch.cat(labels)
                    data = Batch.from_data_list(data)
                else:
                    labels = data.y
                if args.cuda:
                    labels = labels.cuda()
                    data = data.cuda()
                labels = labels.type(torch.long).squeeze(-1)
                if labels.ndim < 1:
                    labels = labels.view(-1)
                multi_label_flag = labels.ndim > 1
                nc = labels.shape[-1] * 2 \
                                   if multi_label_flag \
                                   else data.num_classes[0]
                if isinstance(nc, torch.Tensor):
                    nc = nc.item()
                output = model(data, 
                               nc, 
                               multi_label_flag, 
                               isgraph=labels.shape[0] < data.x.shape[0])
                if "mask" in data.keys:
                    labels, output = labels[data.mask], output[data.mask]
                if test_dataset_name in dataset_list and test_dataset_name != "Facebook":
                    train_mask = data.train_mask
                    if train_mask.ndim > 1:
                        train_mask = train_mask[:, 0]
                    output = output.squeeze(-1)
                    if "mask" in data.keys:
                        train_mask = train_mask[data.mask]
                    output, labels = output[train_mask], labels[train_mask]
                out_ls.append(output)
                label_ls.append(labels)
            output = torch.concat(out_ls, 0)
            labels = torch.concat(label_ls, 0)
            labels = F.one_hot(labels, num_classes=data.num_classes[0]).float()
            labels = torch.log(torch.clamp(labels, min=1e-7, max=1-1e-7*data.num_classes[0]))
            output_mapping, residuals, rank, s = np.linalg.lstsq(output.cpu().numpy(), 
                                                                labels.cpu().numpy(), rcond=None)
            output_mapping = output_mapping.T
            normalizer = torch.eye(labels.shape[-1]) - torch.ones(labels.shape[-1])
            output_mapping, residuals, rank, s = np.linalg.lstsq(normalizer.numpy(), 
                                                                output_mapping, rcond=None)
            output_mapping = torch.tensor(output_mapping).cuda().T

            out_ls = []
            label_ls = []
            for it, data in enumerate(test_data):
                if isinstance(data, list):
                    labels = [d.y for d in data]
                    labels = torch.cat(labels)
                    data = Batch.from_data_list(data)
                else:
                    labels = data.y
                if args.cuda:
                    labels = labels.cuda()
                    data = data.cuda()
                labels = labels.type(torch.long).squeeze(-1)
                if labels.ndim < 1:
                    labels = labels.view(-1)
                multi_label_flag = labels.ndim > 1
                nc = labels.shape[-1] * 2 if multi_label_flag else data.num_classes[0]
                if isinstance(nc, torch.Tensor):
                    nc = nc.item()
                output = model.prediction(data, 
                                          output_mapping,
                                          labels.shape[-1] \
                                              if multi_label_flag else nc, 
                                          multi_label_flag, 
                                          isgraph=labels.shape[0] < data.x.shape[0])
                if "mask" in data.keys:
                    labels, output = labels[data.mask], output[data.mask]
                if test_dataset_name in dataset_list and test_dataset_name != "Facebook":
                    test_mask = data.test_mask if "mask" not in data.keys else data.test_mask[data.mask]
                    if test_mask.ndim > 1:
                        test_mask = test_mask[:, 0]
                    output = output.squeeze(-1)
                    output, labels = output[test_mask], labels[test_mask]
                loss_test = loss_func(output, labels, nc=nc)
                if test_dataset_name in ['yelp-chi', 'ogbn-proteins', 'genius', 'minesweeper', 'tolokers', 'questions']:
                    acc_test = torch.tensor([0])
                    out_ls.append(output)
                    label_ls.append(labels)
                else:
                    acc_test = metric(output, labels)
                acc += acc_test.item()
                running_loss += loss_test.data.item()
                div += 1
            if test_dataset_name in ['yelp-chi', 'ogbn-proteins', 'genius', 'minesweeper', 'tolokers', 'questions']:
                acc = metric(out_ls, label_ls)
            if type(acc) is dict:
                acc_out = ""
                for k, v in acc.items():
                    acc_out += f"{k}={v / div}, "
                acc = acc_out[:-2]
            else:
                acc = round(acc / div, 5)
            avg_acc += acc
    writer.add_scalar('data/test_acc', avg_acc / (ind + 1), epoch)
    return avg_acc / (ind + 1)

training_time_multisplit_datasets = ["SQUIRREL", "CHAMELEON", "ACTOR"]
if __name__ == '__main__':
    # Load data
    data_loader = UniDataLoader()
    print(f"Loading {args.dataset.title()} with {args.align_type} feature ...")
    if args.target == "":
        args.target = args.dataset
    data_loader.load_data(dataset=args.dataset, spilit_type="full", ngbatch=args.ngbatch,
                            nbatch=args.nbatch, fold_idx=args.fold_idx, running_type="pre-train", out_dim=args.align_dim, align_type=args.align_type)
    nclass, nfeats, nedgefeats = data_loader.nclass, data_loader.nfeats, data_loader.nedgefeats
    train_data, val_data = data_loader.train_data, data_loader.val_data
    task_type = data_loader.task_type if len(nclass) == 1 else "single-class"
    if args.target != "":
        data_loader.load_data(dataset=args.target, spilit_type="full", 
                                nbatch=1, fold_idx=args.fold_idx, running_type="test", out_dim=args.align_dim, align_type=args.align_type)
        test_train_data, test_data_list = data_loader.train_data, data_loader.test_data
        test_metrics = data_loader.test_metrics
        test_dataset_names = data_loader.test_dataset_names

    flag = (args.dataset in training_time_multisplit_datasets)
    iter_range = 1
    for i in range(iter_range):
        save_path = 'export/' + args.testmode + args.dataset + '/'
        model_config =  '%.1f_%d_%d_%d_%d_%d/' % (args.dropout, args.d_model, args.n_pnode, args.nlayers, args.q_dim, args.n_q)
        args.fold_idx = i if iter_range > 1 else args.fold_idx
        if args.dataset in training_time_multisplit_datasets:
            model_config = model_config + '%d/' % (args.fold_idx)
            print("Running on split " + str(args.fold_idx))
        save_path = save_path + model_config
        is_exists = os.path.exists(save_path)
        if not is_exists:
            save_path = save_path + "1/"
            os.makedirs(save_path)
        else:
            files = os.listdir(save_path)
            if args.resume_last or args.resume_best:
                file_idx = str(len(files))
                save_path = save_path + file_idx + "/"
            else:
                file_idx = str(len(files) + 1)
                save_path = save_path + file_idx + "/"
                os.makedirs(save_path)
        model, optimizer, loss_func = model_init(args.dataset)
        print('number of parameters:', get_n_params(model))
        name = "Uni"
        logfile = "uni-io"
        scheduler = lr_scheduler.LambdaLR(optimizer, lambda_lr)
        continue_flag = True
        bad_counter = 0
        start_epoch = 0
        best = args.epochs + 1
        acc_best = 0
        writer = SummaryWriter(log_dir=os.path.join(save_path, name))
        timelistio = []
        timelistgnn = []
        if args.resume_last or args.resume_best:
            if args.resume_last:
                fname = save_path + logfile + '_last.pth'
            else:
                fname = save_path + logfile + '_best.pth'

            if os.path.exists(fname):
                data = torch.load(fname)
                torch.set_rng_state(data['torch_rng_state'])
                torch.cuda.set_rng_state(data['cuda_rng_state'])
                np.random.set_state(data['numpy_rng_state'])
                random.setstate(data['random_rng_state'])
                # model.load_state_dict(data['state_dict'], strict=False)
                model_dict = model.state_dict()
                filtered_dict = {k: v for k, v in data['state_dict'].items() if k not in ["class_neuron", 
                                                                                            "node_state_interface.in_subsystem"]}
                model_dict.update(filtered_dict)
                model.load_state_dict(model_dict)
                optimizer.load_state_dict(data['zerognn_optimizer'])
                scheduler.load_state_dict(data['zerognn_scheduler'])
                # start_epoch = data['epoch'] + 1
                # bad_counter = data['patience']
                best = data['best_val_loss']
                print('Resuming from epoch %d, best validation loss %f' % (
                    data['epoch'], data['best_val_loss']))
        else:
            shutil.copy("./model/modules.py", save_path)
            shutil.copy("./model/layers.py", save_path)
            shutil.copy("./model/layer_zoo.py", save_path)
            shutil.copy("./train.py", save_path)
            shutil.copy("./utils/utils.py", save_path)
            shutil.copy("./utils/loss.py", save_path)
        val_des = ', val NaN'
        sum_des = ', bad 0, best NaN'
        l_bad_cnt = -1
        print("Start training...")
        with tqdm(unit='it', total=args.epochs) as tqdm_t:
            for epoch in range(start_epoch, start_epoch + args.epochs):
                if not continue_flag:
                    break
                loss_train_value = model_train(model, optimizer, scheduler)
                train_des = ', %d/%d %.4e' % (len(train_data), len(train_data), loss_train_value)
                torch.save({
                    'torch_rng_state': torch.get_rng_state(),
                    'cuda_rng_state': torch.cuda.get_rng_state(),
                    'numpy_rng_state': np.random.get_state(),
                    'random_rng_state': random.getstate(),
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'zerognn_optimizer': optimizer.state_dict(),
                    'zerognn_scheduler': scheduler.state_dict(),
                    'patience': bad_counter,
                    'best_val_loss': best,
                }, save_path + logfile + "_last.pth")
                if args.valmode:
                    loss_val_value = model_val(model)
                    if loss_val_value < best:
                        best = loss_val_value
                        if bad_counter > l_bad_cnt:
                            l_bad_cnt = bad_counter
                        bad_counter = 0
                    else:
                        bad_counter += 1
                    val_des = ', val %d/%d %f' % (len(val_data), len(val_data), loss_val_value)
                    sum_des = ', bad %i, best %.4f' % (bad_counter, best)
                    tqdm_t.set_description('lr %.4e' % (scheduler.get_last_lr()[0]) + \
                                            train_des + val_des + sum_des)
                    continue_flag = (bad_counter <= args.patience) or (l_bad_cnt == -1)
                if args.target != "" and epoch % 12 == 0:
                    test_acc = model_test(model)
                    if test_acc > acc_best:
                        acc_best = test_acc
                        torch.save({
                            'torch_rng_state': torch.get_rng_state(),
                            'cuda_rng_state': torch.cuda.get_rng_state(),
                            'numpy_rng_state': np.random.get_state(),
                            'random_rng_state': random.getstate(),
                            'epoch': epoch,
                            'state_dict': model.state_dict(),
                            'zerognn_optimizer': optimizer.state_dict(),
                            'zerognn_scheduler': scheduler.state_dict(),
                            'patience': bad_counter,
                            'best_val_loss': best,
                        }, save_path + logfile + "_best.pth")
                tqdm_t.update(1)
        

        print('Exporting data......')

        write_text = "-------training arg-------" + '\n'
        for k, v in vars(args).items():
            if k == "nbatch":
                write_text += "-------dataset arg-------\n"
            elif k == "nlayers":
                write_text += "-------model arg-------\n"
            write_text += f'{k} = {v}\n'
        write_text = write_text + "-------results-------\n"
        fname = '/' + args.dataset + '_result.txt'
        with open(save_path + fname, "w") as f:
            f.write(write_text)
        f.close()
    print("Done!")