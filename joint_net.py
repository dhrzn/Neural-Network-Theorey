#the purpose of this code is to build a neural network that takes in an x and y position
#then spits back out the angles neccesary to achieve said x y position

import numpy as np
np.random.seed(0)

L1 = 1
L2 = 1

#the purpose of the fk function is to make a training set (these are basically practice problems)
#for the network to use and train on
# the function is responsible of making data for the network to train on esentially
def fk(theta1, theta2):
  #foward kinematics equations used to keep the angles acting as our answer key
  #for when we start the inverse kinematics
  #foward uses --> input: angles --> output: tip position [matching the angles to correct xy pos (acts as answer key)]
  #inverse uses --> input: tip position --> output: angles [what network will learn to do]
    x = L1*np.cos(theta1) + L2*np.cos(theta1 + theta2)
    y = L1*np.sin(theta1) + L2*np.sin(theta1 + theta2)
    return x, y

data = []

for i in range(2000):
    theta1 = np.random.uniform(0, np.pi/2) #smaller angle range is easier for the small network to learn so use 1 quadrant for theta1
    theta2 = np.random.uniform(0.3, np.pi-0.3)

    #running fk to obtain xy values corresponding to their correct angles (answer key)
    x, y = fk(theta1, theta2)

    #saving all x and y values with their corresponding thetas
    data.append([theta1, theta2, x, y])


#saving them all in a matrix (this first data set is just to check how the data is organized)
data = np.array(data) #matrix array would be 2000x4 (2000 rows and 4 columns)

#organizing the data so the network can learn inverse kinematics
#inputs for IK are (x,y) | target is to find the correct angles to reach said (x,y)
inputs = data[:,2:4] #captures all x and y values
targets = data[:,0:2] #captures all theta1 and theta2 values
#Note used '2' because the stop number is excluded so only covers 0 and 1

print(inputs.shape, targets.shape)
print(data[0])
print(inputs[0], targets[0])


#-------------------------------------------------------------------------------

#creating a new test set for the network
#(basically a fresh batch to see how well the network is learning aside from its training)

def new_data_set(trial_amount,seed):
  rng = np.random.default_rng(seed) # this sets up the random seed [basically making a random numb generator that starts in the same order]
  data = [] #defining where the data will go for this seed

  #creating the loop
  for i in range(trial_amount):
    theta1 = rng.uniform(0,np.pi/2) #defining the same range
    theta2 = rng.uniform(0.3, np.pi-0.3)
    x,y = fk(theta1,theta2)
    data.append([theta1,theta2,x,y])

  data = np.array(data)
  inputs = data[:,2:4]
  targets = data[:,0:2]

  return inputs, targets #this returns the inputs and answer keys made using the seed


# -----------------------------------------------------------------------------
#here i am making a baseline which would give a reference to how well the network is learning
#important to include b/c its known that taking the mean from theta1 and theta2
#(the output) would produce a really bad output (we are just taking one bad fixed answer)
#with that bad output we compare this output to the testing answer key;
#given that comparison it would generate a bad mse overall
#meaning if network scores as bad as basline its using its (x,y) inputs in a NON useful way
#if it is using (x,y) values usefully and is learning its MSE would be lower

train_inputs, train_targets = new_data_set(2000, 1) #obtaining theta1 and theta2 [this is training]
test_inputs, test_targets = new_data_set(500, 2) #obtaining theta1 and theta2 [this is testing]
mean_angles = train_targets.mean(axis=0) #taking the average of both columns [from training]
print(mean_angles.shape, mean_angles) #shape = (2,) [a 1D array] , first number = theta1 second theta2

#after recieving a fixed guess from the baseline, i will use its output and
#start grading this fixed output to the answer keys given in 'test_targets'
#although it might seem 'unfair' to compare both datas, the purpose of this is
#to measure the error of the simplest guess and it would happen to be large
#because of the large overall error produced I can later reference
#this large error to the error my network produces to determine if its learning with purpose

#prediction: guess array shape = (500,2)   each row looks like [mean theta1, mean theta2]
guess = np.tile(mean_angles, (500, 1)) #this is me obtaining the fixed answer produced from baseline training
print(guess.shape) #the shape would be 500x2 (500 rows and 2 columns)
print(guess[:2])


#calculating the mse mean from guess and test_target errors
mse_mean_angles = np.mean((guess - test_targets)**2)
print(f"the floor baseline for angles is {mse_mean_angles}") #a net work that lands near 0.36 is not doing better than the fixed guess, and a good network would land far below this



#although i calculated the mse on angles (telling me how far off the angles are)
#the arms real job is put its tip on the target given said angles
#example scenario: target is at (1,1) but the baseline's angles make the tip land @ (0.5,1.2)
#tip is off by about 0.54
#chain for baseline: guessed angle --> push through fk --> compare to true target (x,y)
#average 500 distances which would give mean tip error

tip_x, tip_y = fk(guess[:,0], guess[:,1]) #inputing the guess values (theta1,theta2)

#calculating how far off the guesses were to desired tip position
#[calculating mean_tip_pos_error]
tip_pos_error = np.sqrt((tip_x - test_inputs[:,0])**2 + (tip_y - test_inputs[:,1])**2) #this is the distance formula
mean_tip_pos_error = np.mean(tip_pos_error)
print(f"the mean tip position error for baseline testing [floor] is {mean_tip_pos_error}")




#------------------------------------------------------------------------------
#Here i am making another baseline that has an 'okay' score
#the purpose of this is similar to the previous baseline however this baseline
#would have a lower error than the first
#previous baseline says --> "network is not doing better than the fixed guess" [acts as the floor]
#this baseline says --> "network should try to do better than a straight line" [acts as the middle]
#this baseline would be called straight where its able to use (x,y) but cant bend
#because it would climb at one constant rate due to the fixed scales
#different from the first baseline b/c the first never used (x,y) where as this baseline will


#creating a matrix that contains ones
ones = np.ones((2000, 1))

#using the created matrix i combined it with the training inputs (x,y)
#which would transform the training matrix from (2000x2) to (2000x3)
#this was done so calculations are easier
#matrix holds [x y bias]
train_inputs_b = np.column_stack((train_inputs, ones))

#currently i have training_inputs_b and training_target
#because of this my goal is to find the best guess of dials which
#helps to come out as close to the answer key as possible (measured by MSE)
#set up: [training inputs matrix] @ [unknown dials] = [training target (answer key)]
#need to solve for unknown dials

#using lstq because it can solve any shape given
result = np.linalg.lstsq(train_inputs_b, train_targets, rcond=None)
dials = result[0]
print(dials.shape) #would be a 3x2
print(dials)


#creating a new baseline for the testing
ones_test = np.ones((500,1))
test_inputs_b = np.column_stack((test_inputs, ones_test)) #this is the input

#using testing the dials [this predicts the theta1 and theta2]
test_pred = test_inputs_b @ dials #test_inputs_b is 500x3 and dials are 3x2 --> test_pred is a 500x2
#test pred contains theta1 and theta2 predictions


#getting the straight line model's tip pos
baseline_tipx, baseline_tipy = fk(test_pred[:,0],test_pred[:,1])

#determining mean mse baseline from angles
mse_mean_baseline_line = np.mean((test_pred - test_targets)**2)
print(f"the middle baseline for angles is: {mse_mean_baseline_line}")


#determining mean tip position error from baseline
tip_pos_error_baseline_line = np.sqrt((baseline_tipx - test_inputs[:,0])**2 + (baseline_tipy - test_inputs[:,1])**2)
baseline_line_mean_tip_pos_error = np.mean(tip_pos_error_baseline_line)
print(f"the tip position error for baseline testing [middle floor] would be {baseline_line_mean_tip_pos_error}")




# -----------------------------------------------------------------------------
#creating the foward pass for training


#the net work would have 32 neurons meaning each neuron must contain its own dials
#1 neuron must have w1 w2 b
#after the weighted sum, inputs are supposed to go through Relu
#where after hidden layer (after relu) the inputs they proceed to the output layer
#where i would have 2 neurons that have an output for theta1 and theta2 guesses
#x and y inputs --> weighted sum --> Relu --> 2 output neurons
#[input layer] --> hidden layer --> output layer

#creating the dials for the hidden layer
#input would be coming in a (2000x2) matrix
#note: my w1 need 2 columns because w1 accounts for dials 'w1' and 'w2'
rng = np.random.default_rng(33)
#need w1 in a (32x2) however because w1 will be multiplied with inputs (2000x2)
#i need to make it into a (2x32) so that way the weighted sum would become a (2000x32)
#2000x32 --> each neuron 32 neurons would have 2000 weighted sums because we have 2000 inputs
#note: each column is one helper and each row is one input
w1 = rng.uniform(-0.5,0.5,size=(2,32))
b1 = np.zeros((32,)) #it can just be a 1D matrix because each neuron gets 1 bias number
#note used an array of zeros because i want for the bias guess to start off with zero

#these are the weights for the output layer
w2 = rng.uniform(-0.5,0.5,size=(32,2)) #output layer would take in 32 hidden neurons and have 2 output neurons for its guesses for theta1 and theta2
b2 = np.zeros((2,)) #would be a 1D matrix and only need 2 numbers
#one bias number goes for the theta1 guess and the other to the theta2 guess

#finding the weighted sum for hidden layer
weighted_sum_hidden = train_inputs @ w1 + b1
#training inputs contains x and y (2000x2)
#w1 contains dials w1 and w2 (2x32)
#after multiplying inputs with dials i add the bias dial
#(2000x2) * (2x32) = (2000x32) + (32,) that bias is juat added to all 32 biases
print(weighted_sum_hidden.shape) #confirms 2000x32

#applying transfer function using Relu
relu_hidden = np.maximum(0,weighted_sum_hidden) #takes relu for each column and row
print(relu_hidden.shape) #relu output would have same shape as weighted sum (2000x32)
print(np.sum(relu_hidden==0))


#creating the output layer (the two neurons responsible of guessing theta 1 and theta2)

#creating weighted sum for output layer [this is what produces the guesses]
training_prediction = relu_hidden @ w2 + b2 #2000x32 @ 32x2 --> 2000x2 + (2,) [each neuron gets 1 bias added for every row]



#creating foward pass for testing
weighted_sum_testing_hidden = np.maximum(0,test_inputs @ w1 + b1) #contains relu and weighted sum
testing_prediction = weighted_sum_testing_hidden @ w2 + b2 #these are the output guesses for testing


# -----------------------------------------------------------------------------
#creating mse from training and test predictions

#mse and tip erorr from training
mse_training = np.mean((training_prediction - train_targets)**2) #both matricies are 2000x2
print(f"the mse for training is {mse_training}")
#after finding out the guesses for angles from training_prediction
#i am using said angles and using them in foward kinematics to see how well or off the said angles are
#to their corresponding xy pos and rating tip error for each pair
tip_x_training, tip_y_training = fk(training_prediction[:,0], training_prediction[:,1]) #inputing the guess values (theta1,theta2)
tip_error_training = np.mean(np.sqrt((tip_x_training - train_inputs[:,0])**2 + (tip_y_training - train_inputs[:,1])**2))
print(f"the error for training (tip): {tip_error_training}")


#mse testing and tip error for testing
mse_testing = np.mean((testing_prediction - test_targets)**2) #both matricies are 500x2
print(f"the mse testing is {mse_testing}")
tip_x_testing, tip_y_testing = fk(testing_prediction[:,0], testing_prediction[:,1])
tip_error_testing = np.mean(np.sqrt((tip_x_testing - test_inputs[:,0])**2 + (tip_y_testing - test_inputs[:,1])**2))
print(f"the error for testing (tip): {tip_error_testing}")



# -----------------------------------------------------------------------------
#creating the backwards pass
#note: dials include weight and bias 

# pipeline (backward):
# loss slope --> output layer [guesses] [first branch] --> output layer [dials]
# output layer [guesses] [second branch] --> hidden layer [Relu output] --> 
# hidden layer [weighted sum] --> hidden layer [dials]

                      ## for output layer ##
#calculating loss slope for every prediction made [loss slope = 2*(guesses - true answer)/total # of predictions]
loss = 2*((training_prediction - train_targets)/training_prediction.size) 
#divide for the amount of predictions made because i am averaging loss over the total 
#amount of predictions my network has 

#calculating output layer dials [guesses = relu_hidden @ w2 + b2] <-- dials
output_dial_slope_w2 = relu_hidden.T @ loss

output_dial_slope_b2 = np.sum(loss,axis=0) #axis=0 tells to sum down the rows | firsy result is gradient for theta1 bias and second is for theta2
#i summed because the same bias affects all 2,000 predictions (the same theta1 bias affects all theta1 predictions)

relu_slope = (weighted_sum_hidden > 0).astype(float)
#checking every weighted sum in hidden layer to find relu slope
#if weighted sum is positive slope is 1 | if negative or zero slope is 0


                      ## for hidden layer ##
#reference from code: training_prediction = relu_hidden @ w2+ b2

# finding how the loss changes with hidden weighted sums
hidden_output_slope = loss @ w2.T
hidden_weighted_sum_slope = hidden_output_slope * relu_slope

# finding how changing the hidden weights affects the loss
hidden_dial_slope_w1 = train_inputs.T @ hidden_weighted_sum_slope

# finding how changing the hidden biases affects the loss
hidden_dial_slope_b1 = np.sum(hidden_weighted_sum_slope, axis=0)



#-------------------------------- training and testing -----------------------
learning_rate = 0.1

# training using all 2000 examples
for lap in range(5000):

    # forward pass
    weighted_sum_hidden = train_inputs @ w1 + b1
    relu_hidden = np.maximum(0, weighted_sum_hidden)
    training_prediction = relu_hidden @ w2 + b2

    # loss slope
    loss = 2 * (training_prediction - train_targets) / training_prediction.size

    # output layer slopes
    output_dial_slope_w2 = relu_hidden.T @ loss
    output_dial_slope_b2 = np.sum(loss, axis=0)

    # hidden layer slopes
    hidden_output_slope = loss @ w2.T
    relu_slope = (weighted_sum_hidden > 0).astype(float)
    hidden_weighted_sum_slope = hidden_output_slope * relu_slope

    hidden_dial_slope_w1 = train_inputs.T @ hidden_weighted_sum_slope
    hidden_dial_slope_b1 = np.sum(hidden_weighted_sum_slope, axis=0)

    # updating the dials
    w1 = w1 - learning_rate * hidden_dial_slope_w1
    b1 = b1 - learning_rate * hidden_dial_slope_b1

    w2 = w2 - learning_rate * output_dial_slope_w2
    b2 = b2 - learning_rate * output_dial_slope_b2

    # checking training MSE every 100 laps
    if (lap + 1) % 100 == 0:
        #getting the new guesses after updating the dials
        training_prediction = np.maximum(0, train_inputs @ w1 + b1) @ w2 + b2
        mse_training = np.mean((training_prediction - train_targets)**2)
        print("Training lap:", lap + 1, "MSE:", mse_training)




# testing the network using 500 new examples

# forward pass for testing
weighted_sum_testing_hidden = test_inputs @ w1 + b1

relu_testing_hidden = np.maximum(0, weighted_sum_testing_hidden)
testing_prediction = relu_testing_hidden @ w2 + b2

# calculating testing MSE
mse_testing = np.mean((testing_prediction - test_targets)**2)
print("Final testing MSE:", mse_testing)

#calculating final tip error after the network has finished training
#using the guessed angles and pushing them through fk to see how far off the tip is
#to the actual xy pos that was given to the network

tip_x_testing, tip_y_testing = fk(testing_prediction[:,0], testing_prediction[:,1])
tip_error_testing = np.mean(np.sqrt((tip_x_testing - test_inputs[:,0])**2 + (tip_y_testing - test_inputs[:,1])**2))
print(f"Final testing tip error: {tip_error_testing}")
