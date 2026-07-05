#Splitting the dataset into train, validation and test sets
from torchvision import datasets, transforms
from torch.utils.data import random_split,DataLoader
import torch
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report,confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


your_transform=transforms.ToTensor()
full_dataset=datasets.ImageFolder(root='./EuroSAT_RGB',transform=your_transform) 
train_size=int(0.8*len(full_dataset))
val_size=int(0.1*len(full_dataset))
test_size=len(full_dataset)-train_size-val_size
train_set,val_set,test_set=random_split(full_dataset,[train_size,val_size,test_size])

#Preprocessing the images(Resize and normalise them)
train_transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(), #Data augmentation technique to flip the image horizontally with a probability of 0.5
    transforms.RandomVerticalFlip(), #Data augmentation technique to flip the image vertically with a probability of 0.5
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

#Creating DataLoaders for train, validation and test sets

train_loader=DataLoader(train_set,batch_size=32,shuffle=True)
val_loader=DataLoader(val_set,batch_size=32,shuffle=False)
test_loader=DataLoader(test_set,batch_size=32,shuffle=False)


#Building the model

model=models.resnet50(pretrained=True) #Using a pre-trained ResNet50 model
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

for param in model.parameters():
    param.requires_grad=False #Freezing the parameters of the pre-trained model

num_features=model.fc.in_features
num_classes=len(full_dataset.classes)
model.fc=nn.Linear(num_features,num_classes) #Changing the output layer to match the dataset classes
model=model.to(device) #Moving the model to GPU if available

#Training the model

criterion=nn.CrossEntropyLoss() #Using Cross Entropy Loss as the loss function for classification tasks
optimizer=optim.Adam(model.fc.parameters(),lr=0.001) #Using Adam optimizer to update the parameters of the model,to reduce the loss function and improve the accuracy of the model
num_epochs=10 #Number of epochs to train the model
for epoch in range(num_epochs):
    model.train() #Setting the model to training mode
    running_loss=0.0
    for images,labels in train_loader:
        images=images.to(device)
        labels=labels.to(device)

        optimizer.zero_grad() #Clearing the gradients of the optimizer
        outputs=model(images)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        running_loss+=loss.item()
    model.eval()
    correct=0
    total=0

    with torch.no_grad():
        for images,labels in val_loader:
            images=images.to(device)
            labels=labels.to(device)
            outputs=model(images)
            _,predicted=torch.max(outputs.data,1)
            total+=labels.size(0)
            correct+=(predicted==labels).sum().item()
    
    val_accuracy=correct/total
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Validation Accuracy: {val_accuracy:.4f}')


model.eval()
all_preds=[]
all_labels=[]
with torch.no_grad():
    for images,labels in test_loader:
        images=images.to(device)
        outputs=model(images)
        _,predicted=torch.max(outputs.data,1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

class_names=full_dataset.classes
print(classification_report(all_labels,all_preds,target_names=class_names))

cm=confusion_matrix(all_labels,all_preds)
plt.figure(figsize=(10,8))
sns.heatmap(cm,annot=True,fmt='d',xticklabels=class_names,yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()
