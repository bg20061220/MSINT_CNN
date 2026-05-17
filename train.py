import torch 
import torch.nn as nn 
import torch.optim as optim 
from data import get_loaders 
from model import CNN 

train_loader , _ = get_loaders() 

model = CNN() 
optimizer = optim.Adam(model.parameters() , lr = 0.001)
criterion = nn.CrossEntropyLoss() 

for epoch in range(3): 
    for images , labels in train_loader : 
        optimizer.zero_grad() 
        output = model(images)
        loss = criterion(output , labels)
        loss.backward() 
        optimizer.step() 
    print(f"Epoch {epoch+1} loss: {loss.item():.4f}")

torch.save(model.state_dict() , 'model.pth')
print("Model saved to model.pth")

