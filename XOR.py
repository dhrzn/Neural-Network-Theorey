def XOR(A,B,label):
  # foward pass (A,B --> weights/dials --> ReLU --> helper output --> announcer input --> weighted sum --> ReLU --> Loss)
  # ----------------------------------- defining system -------------------------------------------

  #dials for helper 1

  h1_w1 = 0.8
  h1_w2 = -0.5
  h1_b = 0.1


  #dials for helper 2
  h2_w1 = -0.3
  h2_w2 = 0.6
  h2_b = 0.2

  #dials for announcer
  a_w1 = 0.7
  a_w2 = 0.9
  a_b = 0.1

  #---------------------- applying foward pass -------------------------------------------
  # helper 1
  h1_sum = A*h1_w1 + B*h1_w2 + h1_b #weighted sum
  h1_out = max(0, h1_sum)           #ReLU this is the announcer's input

  #helper 2
  h2_sum = A*h2_w1 + B*h2_w2 + h2_b
  h2_out = max(0, h2_sum)           #ReLU this is also announcer's input

  #announcer
  a_sum = h1_out*a_w1 + h2_out*a_w2 + a_b
  a_out = max(0, a_sum)

  #calculating loss
  loss = (label - a_out)**2

  #calculating the slope loss
  loss_slope = 2*(a_out - label)

  # ----------------------------- dial slopes ---------------------------------------
  #helper 1 dial slopes
  w1_slope_H1 = A
  w2_slope_H1 = B
  b_slope_H1 = 1

  #helper 2 dial slopes
  w1_slope_H2 = A
  w2_slope_H2 = B
  b_slope_H2 = 1

  #announcer dial slopes
  w1_slope_A = h1_out
  w2_slope_A = h2_out
  b_slope_A = 1

  # -------------------------------- ReLU slopes ---------------------------------------------
  #finding relu slope for helper 1
  #note that the relu slope for helper 1 comes from h1_out
  if h1_out > 0:
      relu_slope_H1 = 1
  else:
      relu_slope_H1 = 0

  #finding relu slope for helper 2
  #note that the relu slope for helper 2 comes from h2_out
  if h2_out > 0:
      relu_slope_H2 = 1
  else:
      relu_slope_H2 = 0

  #finding relu slope for announcer
  #note that the relu slope for announcer comes from a_out
  if a_out > 0:
      relu_slope_A = 1
  else:
      relu_slope_A = 0

  #------------------------------- applying chain rule to announcer to see how its output affects loss --------------------------------------------------------------------------
  A_chained = loss_slope * relu_slope_A  #measures the announer's output against loss (basically its how loss reacts to the announcer's sum)
  a_w1_chain = A_chained *w1_slope_A     #basically measuring how much slope w1 of announcer affects the loss and to see if the dial makes a difference/ change
  a_w2_chain = A_chained *w2_slope_A     #same idea as message above
  a_b_chained = A_chained * b_slope_A    #same idea as message above


  #------------------------------ applying chain rule to helper 1 to see how its sum (that goes into announcer) affects the loss ------------------------------------------------------
  h1_chained = a_w1*A_chained #we do a_w1 because the output of h1 is scaled by a_w1 when going into the input of announcer
  h1_w1_chain = w1_slope_H1 * relu_slope_H1 *h1_chained
  h1_w2_chain = w2_slope_H1 * relu_slope_H1 * h1_chained
  h1_b_chain = b_slope_H1 * relu_slope_H1 * h1_chained

  # ---------------------------- applying chain rule to helper 2 to see how its sum (that goes into announcer) affects the loss -------------------------------------------------
  h2_chained = a_w2*A_chained #same idea as h1 chained, the output of helper 2 becomes the input of announcer and we are trying to see how that affects loss
  h2_w1_chain = w1_slope_H2 * relu_slope_H2 * h2_chained
  h2_w2_chain = w2_slope_H2 * relu_slope_H2 * h2_chained
  h2_b_chain = b_slope_H2 * relu_slope_H2 * h2_chained


  return [loss, h1_w1_chain, h1_w2_chain, h1_b_chain, h2_w1_chain, h2_w2_chain, h2_b_chain, a_w1_chain, a_w2_chain, a_b_chained]


#running neuron

#collecting all of the losses and slopes after running each pair
all_losses = []
all_slopes = []

#defining the pairs and their true answers
rows = [[0,0],[0,1],[1,0],[1,1]]
labels = [0,1,1,0]   #answer key for all pairs

for row, label in zip(rows, labels):
    #pulling A and B out of row
    A, B = row[0], row[1]

    #calling XOR(A, B, label) and keep what it returns
    result = XOR(A, B, label)

    #saving each of the results to all losses and slopes
    all_losses.append(result[0])
    all_slopes.append(result[1:])

#calculating Mean Squared Error (which is basically how bad/good the neuron network did)
#accounts for all losses for each of the pairs
MSE = (sum(all_losses))/(len(all_losses))

#calculating the averages of each 9 slopes the xor returns
#recall the 9 slopes represent how much each dial contibuted to the loss

#--------------- Note to self---------------------------------------------
#The network has one set of nine dials, and they must work for all four XOR rows at once
#Each row gives every dial its own slope, a push telling that dial which way to turn to help that row.
#The rows often disagree: one row says “turn this dial up” and another says “turn it down.”
#If I updated after each row, the last row would partly undo the earlier ones.
#So I average each dial’s four slopes.
#The average is one combined push, and it is the true slope of the MSE,
#because the MSE is itself the average of the four losses. Updating with it lowers the error across all four rows, not just one.
#-------------------------------------------------------------------------------------
avg_slopes = []
for i in range(len(all_slopes[0])):
  total = 0

  for scenario in all_slopes:
    total += scenario[i]

  avg_slopes.append(total / len(all_slopes))


#updating each dial to their new value to learn from their average slope
dials = [0.8, -0.5, 0.1, -0.3, 0.6, 0.2, 0.7, 0.9, 0.1]
updated_dials = []

for i in range(len(dials)):
  updated_dial_value = dials[i] - (0.1 * avg_slopes[i]) #note the 0.1 is the stepsize/learning rate
  updated_dials.append(updated_dial_value)





#printing the row and the result
print(f"Row: {row} -> Result: {result}")
print(all_losses)  #item 0 is the loss
print(all_slopes)  #everything after item 0 are the 9 slopes
print(MSE)
print(avg_slopes)
print(updated_dials)

