import matplotlib.pyplot as plt

def plot_mu_sigma_distribution(plt: plt, samples: list, mean: float, std: float, title: str ="Distribution", xlabel: str ="x", ylabel: str ="y"):
    ''' Plot a distribution with vertical marks showing the mean and the standard deviation

        plt: matplotlib.pyplot - object to plot to

        samples: list - a list containing the distribution values

        mean: float - mean of distribution

        std: float - std. deviation of distribution

        title: str - title of plot

        xlabel: str - label of x axis

        ylabel: str - label of y axis
    '''
    plt.hist(samples, bins=50, alpha=0.7, label='R', color="#067245", edgecolor="#212137")
    plt.axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.2f}')
    plt.axvline(mean + std, color='red', linestyle=':', label=f'±σ: {std:.2f}')
    plt.axvline(mean - std, color='red', linestyle=':')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
