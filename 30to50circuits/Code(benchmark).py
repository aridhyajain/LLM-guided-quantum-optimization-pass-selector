import matplotlib.pyplot as plt

plt.plot(depths_original, label="Original")
plt.plot(depths_qiskit, label="Qiskit")
plt.plot(depths_llm, label="Your System")

plt.legend()
plt.title("Depth Comparison")
plt.show()