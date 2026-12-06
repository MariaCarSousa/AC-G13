import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils.common_data_funcs import rel


def set_theme():
    sns.set_theme(style = "whitegrid")

def save_fig(path, tight = False):
    plt.tight_layout()
    plt.savefig(path, dpi = 120, bbox_inches = "tight" if tight else None)
    plt.close()
    print(f"  Saved {rel(path)}")
