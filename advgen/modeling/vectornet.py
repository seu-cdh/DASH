from argparse import Namespace

import numpy as np
import torch
from torch import nn

from advgen.modeling.decoder import Decoder
from advgen.modeling.lib import SubGraph, CrossAttention, GlobalGraphRes
import advgen.utils


class RelationNetwork(nn.Module):
    def __init__(self, hidden_size):
        super(RelationNetwork, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512, momentum=1, affine=True),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512, momentum=1, affine=True),
            nn.ReLU(),
        )

        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.double_conv1 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512, momentum=1, affine=True),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512, momentum=1, affine=True),
            nn.ReLU(),
        )  # 14 x 14
        self.double_conv2 = nn.Sequential(
            nn.Conv2d(1024, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256, momentum=1, affine=True),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256, momentum=1, affine=True),
            nn.ReLU(),
        )  # 28 x 28
        self.double_conv3 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128, momentum=1, affine=True),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128, momentum=1, affine=True),
            nn.ReLU(),
        )  # 56 x 56
        self.double_conv4 = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64, momentum=1, affine=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64, momentum=1, affine=True),
            nn.ReLU(),
        )  # 112 x 112

        self.double_conv5 = nn.Sequential(
            nn.Conv2d(128, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size, momentum=1, affine=True),
            nn.ReLU(),
        )  # 224 x 224

    def forward(self, x, concat_features):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.upsample(out)  # block 1
        out = torch.cat((out, concat_features[-1]), dim=1)
        out = self.double_conv1(out)
        out = self.upsample(out)  # block 2
        out = torch.cat((out, concat_features[-2]), dim=1)
        out = self.double_conv2(out)
        out = self.upsample(out)  # block 3
        out = torch.cat((out, concat_features[-3]), dim=1)
        out = self.double_conv3(out)
        out = self.upsample(out)  # block 4
        out = torch.cat((out, concat_features[-4]), dim=1)
        out = self.double_conv4(out)
        out = self.upsample(out)  # block 5
        out = torch.cat((out, concat_features[-5]), dim=1)
        out = self.double_conv5(out)
        return out


class CNNEncoder(nn.Module):
    def __init__(self, hidden_size):
        super(CNNEncoder, self).__init__()
        import torchvision.models as models

        features = list(models.vgg16_bn(weights=None).features)
        in_channels = 60
        self.layer1 = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=3, padding=1))
        self.features = nn.ModuleList(features)[1:]
        self.hidden_size = hidden_size
        self.decoder = RelationNetwork(hidden_size)

    def forward(self, x):
        results = []
        x = self.layer1(x)
        for ii, model in enumerate(self.features):
            x = model(x)
            if ii in {4, 11, 21, 31, 41}:
                results.append(x)

        output = self.decoder(x, results)
        output = output.permute(0, 2, 3, 1)
        assert output.shape == (len(x), 224, 224, self.hidden_size), output.shape
        return output


class VectorNet(nn.Module):
    """
    VectorNet

    It has two main components, sub graph and global graph.

    Sub graph encodes a polyline as a single vector.
    """

    def __init__(self, args: Namespace):
        super(VectorNet, self).__init__()
        hidden_size = args.hidden_size

        self.sub_graph = SubGraph(args, hidden_size)
        self.global_graph = GlobalGraphRes(hidden_size)
        self.laneGCN_A2L = CrossAttention(hidden_size)
        # Original checkpoint also stores the two unused reverse message paths.
        self.laneGCN_L2L = GlobalGraphRes(hidden_size)
        self.laneGCN_L2A = CrossAttention(hidden_size)
        self.cnn_encoder = CNNEncoder(hidden_size)
        self.decoder = Decoder(args)

    def encode(self, mapping, device):
        batch_size = len(mapping)
        images = np.asarray([item["image"] for item in mapping], dtype=np.float32)
        raster = torch.tensor(images, device=device).permute(0, 3, 1, 2).contiguous()
        raster_features = self.cnn_encoder(raster)
        polylines = [
            [torch.tensor(item["matrix"][span], device=device) for span in item["polyline_spans"]]
            for item in mapping
        ]
        elements = advgen.utils.merge_tensors_not_add_dim(polylines, self.sub_graph, 16, device)
        for i, item in enumerate(mapping):
            start = item["map_start_polyline_idx"]
            agents, lanes = elements[i][:start], elements[i][start:]
            context = torch.cat([lanes, agents[0:1]]).unsqueeze(0)
            lanes = lanes + self.laneGCN_A2L(lanes.unsqueeze(0), context).squeeze(0)
            elements[i] = torch.cat([agents, lanes])

        inputs, lengths = advgen.utils.merge_tensors(elements, device=device)
        mask = torch.zeros([batch_size, max(lengths), max(lengths)], device=device)
        for i, length in enumerate(lengths):
            mask[i, :length, :length].fill_(1)
        hidden = self.global_graph(inputs, mask)
        return inputs, lengths, hidden, raster_features

    def forward(self, mapping, device):
        return self.decoder(mapping, *self.encode(mapping, device), device)
