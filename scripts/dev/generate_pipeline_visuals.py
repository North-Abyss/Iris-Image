import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from torchvision import datasets
from PIL import Image

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.family'] = 'serif'

def compress_3bits_to_2trits(binary_vector):
    remainder = len(binary_vector) % 3
    if remainder != 0:
        padding = 3 - remainder
        binary_vector = np.pad(binary_vector, (0, padding), 'constant')
    chunks = binary_vector.reshape(-1, 3)
    powers_of_2 = np.array([4, 2, 1])
    decimals = np.dot(chunks, powers_of_2)
    trit1 = decimals // 3
    trit0 = decimals % 3
    return np.stack((trit1, trit0), axis=1).flatten()

def generate_enhanced_visual():
    out_dir = 'full-paper/figures'
    os.makedirs(out_dir, exist_ok=True)
    
    # Load authentic sample from MNIST dataset (Digit '0')
    datasets.MNIST.mirrors = ['https://ossci-datasets.s3.amazonaws.com/mnist/']
    dataset = datasets.MNIST(root='./data', train=True, download=False)
    sample_img = None
    for img, target in dataset:
        if target == 0:
            sample_img = img
            break
            
    if sample_img is None:
        raise ValueError("Could not find digit 0 in MNIST dataset.")

    # 1. Original Image (28x28)
    arr_orig = np.array(sample_img)

    # 2. Resized to 4x3 minimal grid (12 pixels)
    img_resized = sample_img.resize((3, 4), resample=Image.Resampling.BILINEAR)
    arr_resized = np.array(img_resized)

    # 3. Binarized (12 bits) using median threshold
    threshold = np.median(arr_resized)
    arr_bin = (arr_resized > threshold).astype(int)

    # 4. Compressed to 8 Trits via 2³ -> 3²
    trits = compress_3bits_to_2trits(arr_bin.flatten())
    trits_grid = trits.reshape(2, 4) # 8 trits -> 2x4 grid

    # Figure Setup: 4 panels with arrow connectors
    fig = plt.figure(figsize=(10.5, 2.7), dpi=300)
    
    # Define subplots with width ratios to accommodate arrows
    gs = fig.add_gridspec(1, 7, width_ratios=[1.8, 0.4, 1.8, 0.4, 1.8, 0.4, 2.2], wspace=0.15)
    
    ax0 = fig.add_subplot(gs[0, 0])
    ax_arr1 = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[0, 2])
    ax_arr2 = fig.add_subplot(gs[0, 3])
    ax2 = fig.add_subplot(gs[0, 4])
    ax_arr3 = fig.add_subplot(gs[0, 5])
    ax3 = fig.add_subplot(gs[0, 6])

    # 1. Original
    ax0.imshow(arr_orig, cmap='gray')
    ax0.set_title("(a) Raw MNIST\n($28 \\times 28$)", fontsize=9, fontweight='bold', pad=5)
    ax0.axis('off')

    # Arrow 1: Downsample
    ax_arr1.axis('off')
    ax_arr1.annotate('', xy=(0.85, 0.5), xytext=(0.05, 0.5),
                     arrowprops=dict(facecolor='#333333', edgecolor='#333333', arrowstyle='->', lw=2.0))
    ax_arr1.text(0.45, 0.65, 'Pool', fontsize=7.5, ha='center', va='bottom', fontweight='bold', color='#444444')

    # 2. Downsampled
    ax1.imshow(arr_resized, cmap='gray', interpolation='nearest')
    ax1.set_title("(b) Downsampled\n($4 \\times 3$ Grid)", fontsize=9, fontweight='bold', pad=5)
    for x in range(3):
        for y in range(4):
            val = arr_resized[y, x]
            text_color = 'yellow' if val < 120 else 'black'
            ax1.text(x, y, str(val), color=text_color, ha='center', va='center', fontsize=8, fontweight='bold')
    ax1.axis('off')

    # Arrow 2: Binarize
    ax_arr2.axis('off')
    ax_arr2.annotate('', xy=(0.85, 0.5), xytext=(0.05, 0.5),
                     arrowprops=dict(facecolor='#333333', edgecolor='#333333', arrowstyle='->', lw=2.0))
    ax_arr2.text(0.45, 0.65, 'Thresh', fontsize=7.5, ha='center', va='bottom', fontweight='bold', color='#444444')

    # 3. Binarized
    ax2.imshow(arr_bin, cmap='binary', interpolation='nearest')
    ax2.set_title("(c) Binarized\n(12 Bits)", fontsize=9, fontweight='bold', pad=5)
    for x in range(3):
        for y in range(4):
            val = arr_bin[y, x]
            color = 'white' if val == 1 else 'black'
            ax2.text(x, y, str(val), color=color, ha='center', va='center', fontsize=9.5, fontweight='bold')
    ax2.axis('off')

    # Arrow 3: Compress
    ax_arr3.axis('off')
    ax_arr3.annotate('', xy=(0.85, 0.5), xytext=(0.05, 0.5),
                     arrowprops=dict(facecolor='#333333', edgecolor='#333333', arrowstyle='->', lw=2.0))
    ax_arr3.text(0.45, 0.65, r'$2^3 \to 3^2$', fontsize=7.5, ha='center', va='bottom', fontweight='bold', color='#444444')

    # 4. Q-Ternary State (8 Trits)
    cmap = mpl.colors.ListedColormap(['#440154', '#21918c', '#fde725']) # distinct discrete viridis
    cax = ax3.imshow(trits_grid, cmap=cmap, vmin=0, vmax=2, interpolation='nearest')
    ax3.set_title("(d) Qutrit Register\n(8 Trits)", fontsize=9, fontweight='bold', pad=5)
    for x in range(4):
        for y in range(2):
            val = trits_grid[y, x]
            color = 'black' if val == 2 else 'white'
            ax3.text(x, y, f"|{val}⟩", color=color, ha='center', va='center', fontsize=9, fontweight='bold')
    ax3.axis('off')
    
    cbar = fig.colorbar(cax, ax=ax3, ticks=[0, 1, 2], orientation='vertical', fraction=0.046, pad=0.05)
    cbar.ax.set_yticklabels(['|0⟩', '|1⟩', '|2⟩'], fontsize=8.5)

    plt.savefig(f'{out_dir}/encoding_pipeline.pdf', bbox_inches='tight')
    plt.savefig(f'{out_dir}/encoding_pipeline.png', dpi=1200, bbox_inches='tight')
    plt.close()
    print("Exported enhanced encoding_pipeline.pdf & encoding_pipeline.png")

if __name__ == '__main__':
    generate_enhanced_visual()
