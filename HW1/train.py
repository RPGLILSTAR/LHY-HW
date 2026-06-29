from main import *

train_df, test_df = pd.read_csv('./covid.train.csv',index_col=0), pd.read_csv('./covid.test.csv',index_col=0)
train_data, test_data = train_df.values, test_df.values
del train_df, test_df
train_data, valid_data = train_valid_split(train_data, config['valid_ratio'])
x_train, x_valid, x_test, y_train, y_valid = select_feat(train_data, valid_data, test_data, config['select_all'])
train_dataset = COVID19Dataset(x_train, y_train)
valid_dataset = COVID19Dataset(x_valid, y_valid)
test_dataset = COVID19Dataset(x_test)
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, pin_memory=True)
model = DNN(x_train.shape[1]).to(device)
trainer(train_loader,valid_loader,model,config,device)