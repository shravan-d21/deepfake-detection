import torch.nn as nn
import timm

class ConvNeXtClassifier(nn.Module):
    """ConvNeXt-Base based deepfake detector"""

    def __init__(self, num_classes=2, pretrained=True):
        super(ConvNeXtClassifier, self).__init__()
        # Load the pretrained ConvNeXt-Base model using timm
        self.backbone = timm.create_model('convnext_base', pretrained=pretrained)

        # Get the number of input features for the classifier head
        n_features = self.backbone.head.fc.in_features

        # Replace the original classifier head with a new one for our binary task
        self.backbone.head.fc = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)