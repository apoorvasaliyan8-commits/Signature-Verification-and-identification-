from matplotlib import pyplot as plt

models = ["SVM", "KNN", "Random Forest"]

accuracy = [96, 88, 92]   # already calculated values

plt.figure(figsize=(8,5))
bars = plt.bar(models, accuracy)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy (%)")
plt.ylim(0,100)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + 0.2, yval + 1, f"{yval}%")

plt.show()