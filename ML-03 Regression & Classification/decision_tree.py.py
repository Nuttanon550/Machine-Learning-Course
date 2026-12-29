import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
df = pd.read_csv('household_power_consumption.txt', sep=';', low_memory=False)
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)

cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
df[cols] = df[cols].astype(float)

conditions = [
    (df['Global_active_power'] < 1.0),
    (df['Global_active_power'] >= 1.0) & (df['Global_active_power'] <= 2.5),
    (df['Global_active_power'] > 2.5)
]
choices = [0, 1, 2]
df['Usage_Level'] = np.select(conditions, choices)

features = ['Voltage', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
X = df[features]
y = df['Usage_Level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Low', 'Medium', 'High'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Decision Tree')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(16, 8))
plot_tree(model, feature_names=features, class_names=['Low', 'Medium', 'High'], filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree Visualization')
plt.savefig('decision_tree.png', dpi=300, bbox_inches='tight')
plt.show()
