import math
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from model import DNN
from utility import train_valid_split, predict

class COVID19Dataset(Dataset):
    def __init__(self, x, y=None):
        if y is None:
            self.y = y
        else:
            self.y = torch.FloatTensor(y)
        self.x = torch.FloatTensor(x)

    def __getitem__(self, idx):
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]

    def __len__(self):
        return len(self.x)

def trainer(train_loader,valid_loader,model,config,device):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    n_epochs = config['n_epochs']
    best_loss = math.inf
    early_stop_cnt = 0
    for epoch in range(n_epochs):
        model.train()
        loss_record = []
        train_pbar = tqdm(train_loader,position=0,leave=True)
        train_pbar.set_description(f'Epoch [{epoch + 1}/{n_epochs}]')
        for x, y in train_pbar:
            optimizer.zero_grad()
            x, y = x.to(device),y.to(device)
            pred = model(x)
            loss = criterion(pred,y)
            loss.backward()
            optimizer.step()
            loss_record.append(loss.detach().item())
            train_pbar.set_postfix({'loss': loss.detach().item()})
        mean_train_loss = sum(loss_record) / len(loss_record)
        mean_train_rmse = math.sqrt(mean_train_loss)

        model.eval()
        loss_record = []
        for x, y in valid_loader:
            x,y = x.to(device),y.to(device)
            with torch.no_grad():
                pred = model(x)
                loss = criterion(pred,y)
            loss_record.append(loss.detach().item())
        mean_valid_loss = sum(loss_record) / len(loss_record)
        mean_valid_rmse = math.sqrt(mean_valid_loss)
        print(f'Epoch [{epoch + 1}/{n_epochs}]: Train loss: {mean_train_loss:.4f}, Valid loss: {mean_valid_loss:.4f}')
        if mean_valid_rmse < best_loss:
            best_loss = mean_valid_rmse
            torch.save(model.state_dict(), config['save_path'])
            print('Saving model with loss {:.3f}...'.format(best_loss))
            early_stop_count = 0
        else: 
            early_stop_count += 1

        if early_stop_count >= config['early_stop']:
            print('\nModel is not improving, so we halt the training session.')
            return

def select_feat(train_data,valid_data,test_data,select_all=True):
    y_train,y_valid = train_data[:,-1],valid_data[:,-1]
    raw_x_train, raw_x_valid, raw_x_test = train_data[:,:-1], valid_data[:,:-1], test_data
    if select_all:
        feat_idx = list(range(raw_x_train.shape[1]))
    else:
        feat_idx = list(range(40)) + [57,75]
    return raw_x_train[:,feat_idx], raw_x_valid[:,feat_idx], raw_x_test[:,feat_idx], y_train, y_valid


device = 'cuda' if torch.cuda.is_available() else 'cpu'
config = {
    'select_all':False,
    'valid_ratio':0.2,
    'n_epochs':3000,
    'batch_size':256,
    'learning_rate':0.001,
    'momentum':0.9,
    'weight_decay':1e-5,
    'early_stop':500,
    'save_path':'model.pth'
}



