import numpy as np
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load data
train_matrix = np.loadtxt('2Newsgroups/trainMatrixModified.txt')
train_labels = np.loadtxt('2Newsgroups/trainClasses.txt', dtype=int, usecols=1)
test_matrix = np.loadtxt('2Newsgroups/testMatrixModified.txt')
test_labels = np.loadtxt('2Newsgroups/testClasses.txt', dtype=int, usecols=1)
vocabulary = np.loadtxt('2Newsgroups/modifiedterms.txt', dtype=str)

# Manual Implementation
def train_bernoulli_nb(train_data, train_labels, vocabulary):
    n_docs = train_data.shape[1]
    n_classes = len(np.unique(train_labels))
    n_terms = len(vocabulary)

    # Calculate priors
    priors = np.zeros(n_classes)
    condprob = np.zeros((n_terms, n_classes))

    for c in range(n_classes):
        docs_in_class = train_data[:, train_labels == c]
        n_docs_in_class = docs_in_class.shape[1]
        
        priors[c] = n_docs_in_class / n_docs
        
        for t in range(n_terms):
            # Count documents in class c where term t appears
            docs_with_term = np.sum(docs_in_class[t] > 0)
            
            # Calculate conditional probability with add-one smoothing
            condprob[t, c] = (docs_with_term + 1) / (n_docs_in_class + 2)

    return vocabulary, priors, condprob

def apply_bernoulli_nb(doc, vocabulary, priors, condprob):
    n_classes = len(priors)
    scores = np.zeros(n_classes)

    for c in range(n_classes):
        scores[c] = np.log(priors[c])
        for t, term in enumerate(vocabulary):
            if doc[t] > 0:  # If term appears in the document
                scores[c] += np.log(condprob[t, c])
            else:  # If term does not appear in the document
                scores[c] += np.log(1 - condprob[t, c])

    return np.argmax(scores)

# Train manually
vocabulary, priors, condprob = train_bernoulli_nb(train_matrix, train_labels, vocabulary)

# Classify test data manually
manual_preds = [apply_bernoulli_nb(test_matrix[:, i], vocabulary, priors, condprob) for i in range(test_matrix.shape[1])]

# Train and predict using sklearn
clf = BernoulliNB()
clf.fit(train_matrix.T, train_labels)
sklearn_preds = clf.predict(test_matrix.T)

# Evaluate classifiers
def evaluate(labels, preds, name, file):
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    conf_mat = confusion_matrix(labels, preds)

    file.write(f"Accuracy:{accuracy}\n")
    file.write(f"Precision:{precision}\n")
    file.write(f"Recall:{recall}\n")
    file.write(f"F1:{f1}\n")
    file.write(f"Confusion Matrix:\n")
    for row in conf_mat:
       row_str = ' '.join(str(elem) for elem in row)
       file.write(f"{row_str}\n")
    
    #confusion matrix graph
    cm_display = ConfusionMatrixDisplay(confusion_matrix = conf_mat, display_labels = [0, 1])
    cm_display.plot()
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(f"{name} confusion_matrix.png")
    
    #evaluation metrics graph
    plt.figure()
    plt.plot(['Precision', 'Recall', 'F-score', 'Accuracy'], [precision, recall, f1, accuracy])
    plt.title(f"{name} Evaluation Metrics")
    plt.ylim(0.85, 1.00)
    plt.savefig(f"{name} metrics.png")

# Generate outputs
with open('NBMB_manual.txt', 'w') as file:
    evaluate(test_labels, manual_preds, 'NBMB_manual', file)

with open('NBMB_scikit.txt', 'w') as file:
    evaluate(test_labels, sklearn_preds, 'NBMB_scikit', file)
