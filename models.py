from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, LSTM, Input
from tensorflow.keras.utils import to_categorical
import torch 
import torch.nn as nn

class block(nn.Module):

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super(block, self).__init__()
        self.expansion = 4
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(out_channels, out_channels*self.expansion, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm1d(out_channels*self.expansion)
        self.relu = nn.ReLU()
        self.identity_downsample = identity_downsample

    
    def forward(self, x):
        identity = x.clone()

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.bn3(x)
        
        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)
        
        x += identity
        x = self.relu(x)
        return x
    
class ResNet_1D(nn.Module):

    def __init__(self, block, layers, image_channels, num_classes):
        super(ResNet_1D, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(image_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self.make_layer(block, layers[0], out_channels=64, stride = 1)
        self.layer2 = self.make_layer(block, layers[1], out_channels=128, stride = 2)
        self.layer3 = self.make_layer(block, layers[2], out_channels=256, stride = 2)
        self.layer4 = self.make_layer(block, layers[3], out_channels=512, stride = 2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512*4, num_classes)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    
    def make_layer(self, block, num_residual_blocks, out_channels, stride): # num_residual_blocks - number of times you call the block

        identity_downsample = None
        layers = []

        if stride != 1 or self.in_channels != out_channels*4:
            identity_downsample = nn.Sequential(nn.Conv1d(self.in_channels, out_channels*4, kernel_size=1,
                                                          stride = stride), nn.BatchNorm1d(out_channels*4))
        
        # change number of channels
        # first go from 64 -> 256 
        layers.append(block(self.in_channels, out_channels, identity_downsample, stride)) 
        self.in_channels = out_channels*4 # need to increase num of in channels
       
        # now map from 256 -> 64
        for i in range(num_residual_blocks -1):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

def ResNet18_1D(img_channels=1, num_classes=1000):
    return ResNet_1D(block, [2, 2, 2, 2], img_channels, num_classes) 

def rnn(input, num_classes):
    model = Sequential([
    # Copy ImageNet 64 -> 128 -> 64
    Input(shape=(input, 1)),
    LSTM(64, return_sequences=True),
    LSTM(128, return_sequences=True),
    LSTM(64, return_sequences=True),  

    # another layer of 128 -> 256 -> 128
    LSTM(128, return_sequences=True),
    LSTM(256, return_sequences=True),
    LSTM(128, return_sequences=True),  

    # another layer of 256 -> 512 -> 256
    LSTM(256, return_sequences=True),
    LSTM(512, return_sequences=True),
    LSTM(256, return_sequences=True),  

    # another layer of 256 -> 512 -> 256
    LSTM(128, return_sequences=True),
    LSTM(64, return_sequences=True),
    LSTM(128, return_sequences=False),  

    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
    ])
    return model


