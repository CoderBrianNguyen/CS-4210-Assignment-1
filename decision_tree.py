#-------------------------------------------------------------------------
# AUTHOR: Brian Nguyen
# FILENAME: decision_tree.py
# SPECIFICATION: Creates a decision tree based off entropy from contact_lens.csv
# FOR: CS 4210- Assignment #1
# TIME SPENT: 4 days
#-----------------------------------------------------------*/

#IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas. You have to work here only with standard
# dictionaries, lists, and arrays

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv
db = []
#features
X = []
#Is the individual recommended lenses or no? This is the last 'feature'
Y = []

#reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
      if i > 0: #skipping the header
         db.append (row)
#encode the original categorical training features into numbers and add to the 4D array X.
#--> addd your Python code here
#Calculate the number of features 
numFeatures = len(db[0]) - 1
#Create so that we can add to when we are going to append to X
encode = [{} for i in range(numFeatures)]

X = []
# We must encode the features because the decision tree needs numerical values and not strings
for row in db:
    feature = row[:-1]
    #response = row[-1]
    featuresToEncode = []
    #Go through each instance, encode it to numerical values, and append them to X
    for i, row in enumerate(feature):
        #prevent duplicates from emerging
        if row not in encode[i]:
            encode[i][row] = len(encode[i])
        featuresToEncode.append(encode[i][row])
    X.append(featuresToEncode)

#encode the original categorical training classes into numbers and add to the vector Y.
#--> addd your Python code here
Y = []
responseToEncode = {}
for row in db:
    #Make sure that we have either Yes or No, nothing extra that messes with the values
    response = row[-1].strip()
    if response not in responseToEncode:
        #We hardcode here because of how Yes and No are oriented in the given code for the assignment
        if response == "Yes":
            Y.append(0)
        else:
            Y.append(1)


#fitting the decision tree to the data using entropy as your impurity measure
#--> addd your Python code here
clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=3)
clf = clf.fit(X, Y)

#plotting the decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes','No'], filled=True, rounded=True)
plt.show()