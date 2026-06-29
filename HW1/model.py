from torch import nn


class DNN(nn.Module):
    def __init__(self,input_size):
        super(DNN,self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        self.criterion = nn.MSELoss()

    def forward(self,x):
        return self.net(x).squeeze(1)

