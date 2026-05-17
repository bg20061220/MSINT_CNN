import torch 
from data import get_loaders 
from model import CNN 

_ , test_loader = get_loaders() 

model = CNN() 
model.load_state_dict(torch.load('model.pth'))
model.eval() 

correct = 0 
total = 0 

with torch.no_grad() : 
    for images , labels in test_loader : 
        output = model(images)
        predicted = output.argmax(dim=1)
        correct += (predicted == labels).sum().item() 
        total += labels.size(0)

print(f"Accuracy: {correct/total*100:.2f}%")
