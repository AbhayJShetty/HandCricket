import torch
import random
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms,datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from image_process import OpenCVProcess
from modelNetwork import hand_game_model
from image_plot import image_show
from pathlib import Path

from PIL import Image

tranformData = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.Grayscale(1),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomRotation(degrees = random.randint(0, 90)),
    OpenCVProcess(),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.5], std = [0.5]),
])

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

train_data_file = r"D:\handCricket\new_fingers copy\training"
test_data_file = r"D:\handCricket\new_fingers copy\testing"

train_data = datasets.ImageFolder(
    root = train_data_file,
    transform = tranformData,
    target_transform = None,
)

test_data = datasets.ImageFolder(
    root = test_data_file,
    transform = tranformData,
    target_transform = None,
)

train_dataloader = DataLoader(
    dataset = train_data,
    batch_size = 32,
    shuffle = True
)
test_dataloader = DataLoader(
    dataset = test_data,
    batch_size = 32,
    shuffle = False
)

classes = train_data.classes
image, label = next(iter(train_dataloader))
   
model = hand_game_model(1, 8, 6)

'''param_file = r"D:\handCricket\hand_game.pth"
if not Path(param_file).is_file():
    model.load_state_dict(torch.load(param_file))
    print("Loaded data!")'''

loss_fn = nn.CrossEntropyLoss()
optimizers = torch.optim.Adam(
    params = model.parameters(),
    lr = 0.00001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer = optimizers, 
        mode = 'min',
        factor = .5,
        patience = 1)

epochs = 10
num_classes = len(classes)

trainL, trainA, trainP ,trainR, trainF = [], [], [], [], []
testL, testA, testP, testR, testF = [], [], [], [], []

for epoch in range(epochs):
    print("Epoch : ",epoch + 1)
    train_loss ,train_acc ,train_pre ,train_rec ,train_f1 = 0, 0, 0, 0, 0

    for batch, (X, y) in enumerate(train_dataloader):
        model.train()
        y_pred = model(X)

        loss = loss_fn(y_pred, y)
        train_loss += loss

        optimizers.zero_grad()
        loss.backward()
        optimizers.step()

        train_acc += accuracy_score(y, y_pred.argmax(dim = 1)) * 100
        train_pre += precision_score(y, y_pred.argmax(dim = 1), average = 'macro', zero_division = 0) * 100
        train_rec += recall_score(y, y_pred.argmax(dim = 1), average = 'macro', zero_division = 0) * 100
        train_f1 += f1_score(y, y_pred.argmax(dim = 1), average = 'macro', zero_division = 0) * 100

        if batch % 50 == 0: print("Train batch : ", batch)

    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)
    train_pre /= len(train_dataloader)
    train_rec /= len(train_dataloader)
    train_f1 /= len(train_dataloader)

    trainL.append(train_loss * 100)
    trainA.append(train_acc)
    trainP.append(train_pre)
    trainR.append(train_rec)
    trainF.append(train_f1)

    print(f"Train loss : {train_loss:2f} | Train accuracy : {train_acc:2f} | Train precision : {train_pre:2f} | Train recall : {train_rec:2f} | Train F1 Score : {train_f1:2f}")

    test_loss ,test_acc ,test_pre ,test_rec ,test_f1 = 0, 0, 0, 0, 0

    model.eval()
    test_preds, test_label = [], []
    with torch.inference_mode():
        for batch, (X_test, y_test) in enumerate(test_dataloader):
            y_pred_test = model(X_test)
            y_true_pred = y_pred_test.argmax(dim = 1)
            test_preds.append(y_true_pred)
            test_label.append(y_test)

            test_loss += loss_fn(y_pred_test, y_test)
            test_acc += accuracy_score(y_test, y_pred_test.argmax(dim = 1)) * 100
            test_pre += precision_score(y_test, y_pred_test.argmax(dim = 1), average = 'macro', zero_division = 0) * 100
            test_rec += recall_score(y_test, y_pred_test.argmax(dim = 1), average = 'macro', zero_division = 0) * 100
            test_f1 += f1_score(y_test, y_pred_test.argmax(dim = 1), average = 'macro', zero_division = 0) * 100

            if batch % 50 == 0: print("test batch : ", batch)

        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)
        test_pre /= len(test_dataloader)
        test_rec /= len(test_dataloader)
        test_f1 /= len(test_dataloader)

        testL.append(test_loss * 100)
        testA.append(test_acc)
        testP.append(test_pre)
        testR.append(test_rec)
        testF.append(test_f1)

        test_preds = torch.cat(test_preds)
        test_label = torch.cat(test_label)

        print(f"Test loss : {test_loss:2f} | Test accuracy : {test_acc:2f} | Test precision : {test_pre:2f} | Test recall : {test_rec:2f} | Test F1 Score : {test_f1:2f}")
    scheduler.step(test_loss)

torch.save(model.state_dict(), "hand_game.pth")

from mlxtend.plotting import plot_confusion_matrix
import torchmetrics
import matplotlib.pyplot as plt

conmat = torchmetrics.ConfusionMatrix("multiclass", num_classes = 6)
conmat_tensor = conmat(preds = test_preds, target = test_label)

fig, ax = plot_confusion_matrix(
    conf_mat = conmat_tensor.numpy(),
    class_names = classes,
    figsize = (5, 5)
)

epochs = range(1, epochs + 1)
plt.figure(figsize=(14, 10))

trainL = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in trainL]
trainA = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in trainA]
trainP = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in trainP]
trainR = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in trainR]
trainF = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in trainF]

testL  = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in testL]
testA  = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in testA]
testP  = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in testP]
testR  = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in testR]
testF  = [x.detach().item() if isinstance(x, torch.Tensor) else x for x in testF]

# --- Training Metrics ---
plt.subplot(2, 1, 1)
plt.plot(epochs, trainL, label='Train Loss', color='red', marker='o')
plt.plot(epochs, trainA, label='Train Accuracy', color='blue', marker='o')
plt.plot(epochs, trainP, label='Train Precision', color='green', marker='o')
plt.plot(epochs, trainR, label='Train Recall', color='orange', marker='o')
plt.plot(epochs, trainF, label='Train F1 Score', color='purple', marker='o')
plt.title('Training Metrics')
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# --- Testing Metrics ---
plt.subplot(2, 1, 2)
plt.plot(epochs, testL, label='Test Loss', color='red', linestyle='--', marker='s')
plt.plot(epochs, testA, label='Test Accuracy', color='blue', linestyle='--', marker='s')
plt.plot(epochs, testP, label='Test Precision', color='green', linestyle='--', marker='s')
plt.plot(epochs, testR, label='Test Recall', color='orange', linestyle='--', marker='s')
plt.plot(epochs, testF, label='Test F1 Score', color='purple', linestyle='--', marker='s')
plt.title('Testing Metrics')
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print(classification_report(y_true = test_label, y_pred = test_preds, target_names = classes))

example = []
images = [r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_18_Pro.jpg", 
          r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_08_Pro.jpg",
          r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_05_Pro.jpg",
          r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_11_Pro.jpg",
          r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_13_Pro.jpg",
          r"C:\Users\User\OneDrive\Pictures\Camera Roll 1\WIN_20250728_21_30_15_Pro.jpg"]

def give_img_path(index):
    image_path = images[index]
    img = Image.open(image_path)
    return OpenCVProcess()(img)

for i in range(6):
    processed_pil = give_img_path(i)
    example.append(tranformData(processed_pil).unsqueeze(dim = 0))

tranformData = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.Grayscale(1),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.5], std = [0.5])
])

model.eval()
with torch.inference_mode():
    for i in range(6):
        y = model(example[i])
        print(torch.softmax(y.squeeze(), dim = 0).argmax().item())
        image_show(example[i])