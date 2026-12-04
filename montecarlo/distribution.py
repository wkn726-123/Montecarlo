import matplotlib.pyplot as plt

def plot_mu_sigma_distribution(plt, samples, mean, std, title="Distribution", xlabel="x", ylabel="y"):
    plt.hist(samples, bins=50, alpha=0.7, label='R', color="#067245", edgecolor="#212137")
    plt.axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.2f}')
    plt.axvline(mean + std, color='red', linestyle=':', label=f'±σ: {std:.2f}')
    plt.axvline(mean - std, color='red', linestyle=':')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
