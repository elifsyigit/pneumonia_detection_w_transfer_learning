from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from transfer_learning import data_test
from matplotlib import pyplot as plt
model = load_model('best_model.keras')
prediction_probabilities = model.predict(data_test  ,verbose=1)
predicted_classes = (prediction_probabilities > 0.5).astype(int).ravel()
true_classes = data_test.classes

class_names = data_test.class_indices

cm = confusion_matrix(true_classes, predicted_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
plt.figure(figsize=(8, 8))
disp.plot(cmap='Blues',colorbar=False)
plt.title('Confusion Matrix')
plt.show()