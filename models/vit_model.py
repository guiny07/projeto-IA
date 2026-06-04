import timm 
import torch.nn as nn 

def create_vit_model(num_classes=43):

    model = timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True
    )

    in_features = model.head.in_features

    model.head = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )

    return model