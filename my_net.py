import torch
from torch import nn
import torch.nn.functional as F
import torch.nn.init as init


def kaiming_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        init.kaiming_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)


class wrn_nn(nn.Module):
    def __init__(self, L1, L2, L3, L4, L5, inner_dim, embedding_dim):
        super(wrn_nn, self).__init__()
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3
        self.L4 = L4
        self.L5 = L5
        self.inner_dim = inner_dim
        self.embedding_dim = embedding_dim
        if inner_dim != L5:
            raise ValueError(
                f"inner_dim must equal L5 for wrn_nn (got inner_dim={inner_dim}, L5={L5}); "
                "the final linear layer expects inner_dim*2*2 features after AdaptiveAvgPool2d((2, 2))."
            )

        self.conv_1_L1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=L1, kernel_size=3, stride=1, padding='same', bias=False),
            nn.BatchNorm2d(self.L1),
        )

        self.conv_L1_L2_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L1, out_channels=self.L2, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L2_L3_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L2, out_channels=self.L3, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L3_L4_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L3, out_channels=self.L4, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L4))
        self.conv_L4_L5_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L4, out_channels=self.L5, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L5))

        self.conv_L1_L1_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L1, out_channels=self.L1, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L1))
        self.conv_L2_L2_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L2, out_channels=self.L2, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L3_L3_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L3, out_channels=self.L3, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L4_L4_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L4, out_channels=self.L4, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L4))
        self.conv_L5_L5_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L5, out_channels=self.L5, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L5))

        self.adaptive_pool2d = nn.AdaptiveAvgPool2d((2, 2))
        self.flatten = nn.Flatten()
        self.lin = nn.Linear(self.inner_dim * 2 * 2, self.embedding_dim)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        act = nn.ReLU()
        x = self.conv_1_L1(x)
        x = act(x)
        res = x
        # L1/1
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        # L1/2
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        # L1/3
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        # L1/4
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res

        res = self.conv_L1_L2_3_down(x)
        # L2/1
        x = act(self.conv_L1_L2_3_down(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        # L2/2
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        # L2/3
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        # L2/4
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res

        # L3
        res = self.conv_L2_L3_3_down(x)
        # L3/1
        x = act(self.conv_L2_L3_3_down(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        # L3/2
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        # L3/3
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        # L3/4
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res

        # L4
        res = self.conv_L3_L4_3_down(x)
        # L4/1
        x = act(self.conv_L3_L4_3_down(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        # L4/2
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        # L4/3
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        # L4/4
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res

        # L5
        res = self.conv_L4_L5_3_down(x)
        # L5/1
        x = act(self.conv_L4_L5_3_down(x))
        x = act(self.conv_L5_L5_3_keep(x)) + res
        res = x
        # L5/2
        x = act(self.conv_L5_L5_3_keep(x))
        x = act(self.conv_L5_L5_3_keep(x)) + res
        res = x
        # L5/3
        x = act(self.conv_L5_L5_3_keep(x))
        x = act(self.conv_L5_L5_3_keep(x)) + res
        res = x
        # L5/4
        x = act(self.conv_L5_L5_3_keep(x))
        x = act(self.conv_L5_L5_3_keep(x)) + res

        x = self.adaptive_pool2d(x)
        x = self.flatten(x)
        x = self.lin(x)
        return x


# Autoencoder approach
class VariationalEncoder(nn.Module):
    def __init__(self, L1, L2, L3, L4, inner_dim, embedding_dim):
        super(VariationalEncoder, self).__init__()
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3
        self.L4 = L4
        self.inner_dim = inner_dim
        self.embedding_dim = embedding_dim
        self.conv_1_L1 = nn.Sequential(nn.Conv2d(in_channels=1, out_channels=L1, kernel_size=7, stride=2, padding=3, bias=False), nn.BatchNorm2d(self.L1))
        self.conv_L1_L1_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L1, out_channels=self.L1, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L1))
        self.conv_L1_L2_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L1, out_channels=self.L2, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L2_L2_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L2, out_channels=self.L2, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L2_L3_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L2, out_channels=self.L3, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L3_L3_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L3, out_channels=self.L3, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L3_L4_3_down = nn.Sequential(nn.Conv2d(in_channels=self.L3, out_channels=self.L4, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(self.L4))
        self.conv_L4_L4_3_keep = nn.Sequential(nn.Conv2d(in_channels=self.L4, out_channels=self.L4, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L4))
        self.drop = nn.Dropout(0.1)

        self.pool2d = nn.MaxPool2d(2, return_indices=True)
        self.lin = nn.Linear(self.inner_dim * 2 * 2, self.embedding_dim)

        # Adding mean and sigma projections
        self.mu = nn.Linear(self.inner_dim, self.embedding_dim)
        self.sigma = nn.Linear(self.inner_dim, self.embedding_dim)
        self.kl = 0

    def weight_init(self):
        for m in self.modules():
            kaiming_init(m)

    def forward(self, x):
        act = nn.LeakyReLU(0.2)
        x = self.conv_1_L1(x)
        x = act(x)
        res = x

        # L1
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep(x))
        x = act(self.conv_L1_L1_3_keep(x)) + res
        res = self.conv_L1_L2_3_down(x)

        # L2
        x = act(self.conv_L1_L2_3_down(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep(x))
        x = act(self.conv_L2_L2_3_keep(x)) + res
        res = self.conv_L2_L3_3_down(x)

        # L3
        x = act(self.conv_L2_L3_3_down(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep(x))
        x = act(self.conv_L3_L3_3_keep(x)) + res
        res = self.conv_L3_L4_3_down(x)

        # L4
        x = act(self.conv_L3_L4_3_down(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep(x))
        x = act(self.conv_L4_L4_3_keep(x)) + res

        x, pool_ind = self.pool2d(x)
        x = torch.flatten(x, start_dim=1)

        x_mu = self.mu(x)
        x_sigma = torch.exp(self.sigma(x))
        eps = torch.randn_like(x_mu)
        z = x_mu + x_sigma * eps

        # KL divergence term (kept for compatibility; not used by train.py)
        self.kl = (x_sigma ** 2 + x_mu ** 2 - torch.log(x_sigma) - 0.5).sum()
        return z, pool_ind


class Decoder(nn.Module):
    def __init__(self, L1, L2, L3, L4, inner_dim, embedding_dim, pool_ind=0):
        super().__init__()
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3
        self.L4 = L4
        self.inner_dim = inner_dim
        self.embedding_dim = embedding_dim
        self.pool_ind = pool_ind

        self.decoder_lin = nn.Linear(self.embedding_dim, self.inner_dim)
        self.unflatten = nn.Unflatten(dim=1, unflattened_size=(self.L4, 8, 8))
        self.unpool = nn.MaxUnpool2d(2)
        self.drop = nn.Dropout(0.1)

        self.conv_L1_1_D = nn.Sequential(nn.ConvTranspose2d(in_channels=L1, out_channels=1, kernel_size=7, stride=2, padding=3, output_padding=1, bias=False), nn.BatchNorm2d(1))
        self.conv_L1_L1_3_keep_D = nn.Sequential(nn.Conv2d(in_channels=self.L1, out_channels=self.L1, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L1))
        self.conv_L2_L1_3_up_D = nn.Sequential(nn.ConvTranspose2d(in_channels=self.L2, out_channels=self.L1, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False), nn.BatchNorm2d(self.L1))
        self.conv_L2_L2_3_keep_D = nn.Sequential(nn.Conv2d(in_channels=self.L2, out_channels=self.L2, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L3_L2_3_up_D = nn.Sequential(nn.ConvTranspose2d(in_channels=self.L3, out_channels=self.L2, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False), nn.BatchNorm2d(self.L2))
        self.conv_L3_L3_3_keep_D = nn.Sequential(nn.Conv2d(in_channels=self.L3, out_channels=self.L3, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L4_L3_3_up_D = nn.Sequential(nn.ConvTranspose2d(in_channels=self.L4, out_channels=self.L3, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False), nn.BatchNorm2d(self.L3))
        self.conv_L4_L4_3_keep_D = nn.Sequential(nn.Conv2d(in_channels=self.L4, out_channels=self.L4, kernel_size=3, stride=1, padding='same', bias=False), nn.BatchNorm2d(self.L4))

    def forward(self, x):
        act = nn.LeakyReLU(0.2)
        x = self.decoder_lin(x)
        x = self.unflatten(x)
        x = self.unpool(x, self.pool_ind)

        # L4
        res = x
        x = act(self.conv_L4_L4_3_keep_D(x))
        x = act(self.conv_L4_L4_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep_D(x))
        x = act(self.conv_L4_L4_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep_D(x))
        x = act(self.conv_L4_L4_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L4_L4_3_keep_D(x))
        x = act(self.conv_L4_L4_3_keep_D(x)) + res

        # L3
        res = self.conv_L4_L3_3_up_D(x)
        x = act(self.conv_L4_L3_3_up_D(x))
        x = act(self.conv_L3_L3_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep_D(x))
        x = act(self.conv_L3_L3_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep_D(x))
        x = act(self.conv_L3_L3_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L3_L3_3_keep_D(x))
        x = act(self.conv_L3_L3_3_keep_D(x)) + res

        # L2
        res = self.conv_L3_L2_3_up_D(x)
        x = act(self.conv_L3_L2_3_up_D(x))
        x = act(self.conv_L2_L2_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep_D(x))
        x = act(self.conv_L2_L2_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep_D(x))
        x = act(self.conv_L2_L2_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L2_L2_3_keep_D(x))
        x = act(self.conv_L2_L2_3_keep_D(x)) + res

        # L1
        res = self.conv_L2_L1_3_up_D(x)
        x = act(self.conv_L2_L1_3_up_D(x))
        x = act(self.conv_L1_L1_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep_D(x))
        x = act(self.conv_L1_L1_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep_D(x))
        x = act(self.conv_L1_L1_3_keep_D(x)) + res
        res = x
        x = act(self.conv_L1_L1_3_keep_D(x))
        x = act(self.conv_L1_L1_3_keep_D(x)) + res

        x = self.conv_L1_1_D(x)
        return x


class VariationalAutoencoder(nn.Module):
    def __init__(self, L1, L2, L3, L4, inner_dim, embedding_dim):
        super(VariationalAutoencoder, self).__init__()
        self.encoder = VariationalEncoder(L1, L2, L3, L4, inner_dim, embedding_dim)
        self.decoder = Decoder(L1, L2, L3, L4, inner_dim, embedding_dim)

    def forward(self, x):
        z, ind = self.encoder(x)
        self.decoder.pool_ind = ind
        return self.decoder(z)
