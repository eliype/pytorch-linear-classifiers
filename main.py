from types import new_class

import numpy as np
import torch
from torch import nn
from torch import optim
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

import models
import helpers

np.random.seed(42)
torch.manual_seed(42)


def task_3_1(train_set,test_set,validation_set):

    train_accuracy = []
    test_accuracy = []
    validation_accuracy = []

    best_ridge = None
    worst_ridge = None

    lambda_values = range(0,11,2)
    for lab in lambda_values:

        ridge_regression = models.Ridge_Regression(lab)
        ridge_regression.fit(train_set[:,0:2], train_set[:,2])

        train_pred = ridge_regression.predict(train_set[:,0:2])
        test_pred = ridge_regression.predict(test_set[:,0:2])
        validation_pred = ridge_regression.predict(validation_set[:,0:2])

        train_accuracy.append(np.sum(train_pred == train_set[:,2])/len(train_set))
        test_accuracy.append(np.sum(test_pred == test_set[:,2])/len(test_set))
        validation_accuracy.append(np.sum(validation_pred == validation_set[:,2])/len(validation_set))

        if validation_accuracy[-1] == np.max(validation_accuracy):
            best_ridge = ridge_regression
        if validation_accuracy[-1] == np.min(validation_accuracy):
            worst_ridge = ridge_regression


    plt.figure(figsize=(10, 6))
    plt.plot(lambda_values, train_accuracy, 'o-', label='Training', linewidth=2)
    plt.plot(lambda_values, validation_accuracy, 's-', label='Validation', linewidth=2)
    plt.plot(lambda_values, test_accuracy, '^-', label='Test', linewidth=2)

    best_validation_index = np.argmax(validation_accuracy)
    best_test_accuracy = test_accuracy[best_validation_index]
    best_lambda_value = lambda_values[best_validation_index]

    worst_validation_index = np.argmin(validation_accuracy)
    worst_lambda_value = lambda_values[worst_validation_index]

    plt.plot(best_lambda_value, best_test_accuracy, 'r*', markersize=15 ,label='Best Validation')
    plt.xlabel('λ (Lambda)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Accuracy vs. Regularization Parameter', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print("The test accuracy of the best model according to the validation set: ",best_test_accuracy)
    helpers.plot_decision_boundaries(best_ridge,test_set[:,0:2],test_set[:,2],"best Ridge Regression (λ = "+str(best_lambda_value) + ")")
    helpers.plot_decision_boundaries(worst_ridge,test_set[:,0:2],test_set[:,2],"worst Ridge Regression (λ = "+str(worst_lambda_value) + ")")


def task_4():

    f = lambda x,y: (x-3)**2 +(y - 5)**2
    grad = lambda x,y : np.array([2*(x - 3),2*(y - 5)])
    alpha = 0.1

    vector = np.array([0,0])
    steps = np.array([0,0])
    for i in range(1000):

        vector = vector - alpha * grad(vector[0],vector[1])
        steps = np.vstack([steps,vector])

    print("vector = ",vector)
    print("f( vector) = ",f(vector[0],vector[1]))

    plt.plot(steps[:,0], steps[:,1], 'o-', label='Optimized vector', linewidth=2)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title('Gradient Descent in NumPy', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def logistic_regression_mult(train_set,validation_set,test_set,epochs,gamma,lr_set):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset =  torch.utils.data.TensorDataset(train_set[:,0:2].float(), train_set[:,2].long())
    validation_dataset = torch.utils.data.TensorDataset(validation_set[:,0:2].float(),validation_set[:,2].long())
    test_dataset = torch.utils.data.TensorDataset(test_set[:,0:2].float(), test_set[:,2].long())
    tensors = train_dataset.tensors
    n_class = len(torch.unique(tensors[1]))

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    validation_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=32, shuffle=False)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,batch_size=32, shuffle=False)


    num_epochs = epochs
    best_validation_accuracy = 0
    best_model_lr = 0

    all_model_losses = {lr_set[0]:np.zeros((3,)),lr_set[1]:np.zeros((3,)),lr_set[2]:np.zeros((3,))}
    all_model_accuracy = {lr_set[0]:np.zeros((3,)),lr_set[1]:np.zeros((3,)),lr_set[2]:np.zeros((3,))}
    
    for lr in lr_set:

        model = models.Logistic_Regression(2, n_class)
        model.to(device)
        criterion = nn.CrossEntropyLoss()

        optimizer = optim.SGD(model.parameters(), lr=lr)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=gamma)

        for epoch in range(num_epochs):

            val_loss = 0
            ep_correct_preds = 0
            model.train()
            for inputs,labels in train_dataloader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                val_loss += loss.item() * inputs.size(0)

                outputs = nn.functional.softmax(outputs,dim=1)
                ep_correct_preds += torch.sum( torch.argmax(outputs,dim = 1) == labels).item()

            train_loss = val_loss / len(train_set)
            train_accuracy = ep_correct_preds / len(train_dataset)

            # print(f'Epoch [{epoch + 1}/{num_epochs}] with {lr} lr, Loss: {train_loss.item():.4f}, Accuracy: {train_accuracy:.4f}')

            loss_values = []
            pred = 0
            model.eval()
            for inputs,labels in validation_dataloader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                outputs = model(inputs)
                outputs1 = nn.functional.softmax(outputs,dim=1)
                pred += torch.sum( torch.argmax(outputs1,dim = 1) == labels).item()
                loss = criterion(outputs, labels)
                loss_values.append(loss.item())

            validation_loss = np.mean(loss_values)

            validation_accuracy = pred / len(validation_set)
            if validation_accuracy >= best_validation_accuracy:
                torch.save(model.state_dict(),'model.pt')
                best_validation_accuracy = validation_accuracy
                best_model_lr = lr

            # print(f'Epoch [{epoch + 1}/{num_epochs}] with {lr} lr,validation Accuracy: {validation_accuracy:.4f}')
            pred = 0
            loss_values = []
            model.eval()
            for inputs, labels in test_dataloader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                outputs = model(inputs)
                outputs1 = nn.functional.softmax(outputs,dim=1)
                pred += torch.sum( torch.argmax(outputs1,dim = 1) == labels).item()
                loss = criterion(outputs, labels)
                loss_values.append(loss.item())

            test_loss = np.mean(loss_values)
            test_accuracy = pred / len(test_set)
            

            # print(f'Epoch [{epoch + 1}/{num_epochs}] with {lr} lr,test loss: {test_loss:.4f}\n')

            all_model_losses[lr] = np.vstack([all_model_losses[lr],np.array([train_loss,validation_loss,test_loss])])
            all_model_accuracy[lr] = np.vstack([all_model_accuracy[lr],np.array([train_accuracy,validation_accuracy,test_accuracy])])

            if gamma != 0:
                lr_scheduler.step()

    return [all_model_losses, all_model_accuracy,best_model_lr,best_validation_accuracy]



def task_6_3(train_set, validation_set, test_set):

    data = logistic_regression_mult(train_set, validation_set,test_set,10,0,[0.1,0.01,0.001])

    best_validation_model = models.Logistic_Regression(2,2)
    best_validation_model.load_state_dict(torch.load('model.pt'))
    helpers.plot_decision_boundaries(best_validation_model, train_set[:, 0:2].data.numpy(), train_set[:, 2].data.numpy(),
                                     "The best validation model "
                                     + f'({data[3]:.4f}% with {data[2]:.3f})')

    best_model = data[0][data[2]][1:]
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(10), best_model[:, 0], 'b-o', label='Training Loss', linewidth=2)
    plt.plot(range(10), best_model[:, 1], 'r-o', label='Validation Loss', linewidth=2)
    plt.plot(range(10), best_model[:, 2], 'g-o', label='Test Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training, Validation, and Test Loss over Epochs', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def task_6_4(train_set, validation_set, test_set):
    lr_set = [0.01,0.001,0.0003]
    data = logistic_regression_mult(train_set, validation_set, test_set,30,0.3,lr_set)
    n_class = len(torch.unique(train_set[:,2]))

    lr1 = data[1][0.01]
    lr2 = data[1][0.001]
    lr3 = data[1][0.0003]

    best_lr = data[1][data[2]]
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(lr_set, [lr1[30,1],lr2[30,1],lr3[30,1]], 'b-o', label='validation accuracy', linewidth=2)
    plt.plot(lr_set, [lr1[30,2],lr2[30,2],lr3[30,2]], 'g-o', label='Test accuracy', linewidth=2)

    plt.plot(data[2], best_lr[30,2], 'r*', markersize=15, label='Best test accuracy')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Validation, and Test accuracy over learniong rate', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f'Best learning rate {data[2]} according the validation accuracy {data[3]}'
          f' with {best_lr[29,2]} test accuracy')

    best_validation_model = models.Logistic_Regression(2, n_class)
    best_validation_model.load_state_dict(torch.load('model.pt'))

    best_model = data[0][data[2]][1:]
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(30), best_model[:, 0], 'b-o', label='Training Loss', linewidth=2)
    plt.plot(range(30), best_model[:, 1], 'r-o', label='Validation Loss', linewidth=2)
    plt.plot(range(30), best_model[:, 2], 'g-o', label='Test Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training, Validation, and Test Loss over Epochs', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    best_model = best_lr[1:]
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(30), best_model[:, 0], 'b-o', label='Training accuracy', linewidth=2)
    plt.plot(range(30), best_model[:, 1], 'r-o', label='Validation accuracy', linewidth=2)
    plt.plot(range(30), best_model[:, 2], 'g-o', label='Test accuracy', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('accuracy', fontsize=12)
    plt.title('Training, Validation, and Test accuracy over Epochs', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    visualize_set = test_set.data.numpy()
    helpers.plot_decision_boundaries(best_validation_model, visualize_set[:, 0:2], visualize_set[:, 2],"logistic regression with lr = 0.01")


def decisionTreeModel(train_set,test_set,max_depth):

    decisionTree = DecisionTreeClassifier(max_depth=max_depth)
    decisionTree.fit(train_set[:, 0:2], train_set[:,2])

    y_pred = decisionTree.predict(test_set[:, 0:2])
    accuracy = np.mean(y_pred == test_set[:, 2])

    helpers.plot_decision_boundaries(decisionTree, test_set[:, 0:2], test_set[:, 2],f'decision tree ({max_depth} max length)')
    print(f'Decision tree with max depth of {max_depth} has {accuracy} accuracy.')


if __name__ == '__main__':

    train = helpers.read_data_demo('train.csv')[0]
    test = helpers.read_data_demo('test.csv')[0]
    validation = helpers.read_data_demo('validation.csv')[0]

    # task_3_1(train,test,validation)
    # task_4()
    # task_6_3(torch.from_numpy(train),torch.from_numpy(validation),torch.from_numpy(test))

    train_mult = helpers.read_data_demo('train_multiclass.csv')[0]
    validation_mult = helpers.read_data_demo('validation_multiclass.csv')[0]
    test_mult = helpers.read_data_demo('test_multiclass.csv')[0]

    task_6_4(torch.from_numpy(train_mult),torch.from_numpy(validation_mult),torch.from_numpy(test_mult))

    # decisionTreeModel(train_mult,test_mult,2)
    # decisionTreeModel(train_mult,test_mult,10)

