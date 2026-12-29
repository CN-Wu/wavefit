from wavefit.core.phase_retrieval import multi_plane_gs
import cupy as cp
import matplotlib.pyplot as plt

# ========== 参数 ==========
N = 512  # 采样点
dx = 5e-6  # 采样间距
wavelength = 532e-9  # 波长
z_list = [0.0, 0.00001, 0.00002]  # 三个传播平面（单位：m）

# ========== 坐标网格 ==========
x = cp.linspace(-N / 2, N / 2 - 1, N) * dx
X, Y = cp.meshgrid(x, x)
r = cp.sqrt(X**2 + Y**2)

# ========== 定义近场高斯光束 + 指定相位 ==========
w0 = 0.1e-3  # 高斯半径
amp = cp.exp(-((r / w0) ** 2))

# 生成相位（例如球差） φ = α * r^4
alpha = 1e9  # 球差强度，可调整
phase = alpha * r**4 * 0
field0 = amp * cp.exp(1j * phase)


# Use the same FFT ordering and propagation kernel as the reconstruction.
from wavefit.core.propagation import angular_spectrum_propagation

I_meas_list = []
for z in z_list:
    E_z, _ = angular_spectrum_propagation(field0, dx, wavelength, z)
    I_meas_list.append(cp.abs(E_z) ** 2)

# ========== 可视化 ==========
fig, axs = plt.subplots(1, len(z_list), figsize=(15, 4))
x = cp.asnumpy(x)
for i, z in enumerate(z_list):
    axs[i].imshow(
        cp.asnumpy(cp.log10(I_meas_list[i] + 1e-8)),
        cmap="inferno",
        extent=[x[0] * 1e3, x[-1] * 1e3, x[0] * 1e3, x[-1] * 1e3],
    )
    axs[i].set_title(f"z = {z*1e3:.1f} mm")
    axs[i].set_xlabel("x [mm]")
    axs[i].set_ylabel("y [mm]")
plt.tight_layout()
plt.show()
