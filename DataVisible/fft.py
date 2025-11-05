import numpy as np
import matplotlib.pyplot as plt

# 1. 计算我们手动计算过的简单例子
x_simple = np.array([1, 0, -1, 0])
X_simple = np.fft.fft(x_simple)

print(f"信号: {x_simple}")
# 输出结果是复数，我们用 np.round 去掉浮点误差
print(f"FFT 结果: {np.round(X_simple)}")
# 输出: FFT 结果: [0.+0.j 2.+0.j 0.+0.j 2.+0.j]
# 这与我们手动计算的结果完全一致！

# 2. 一个更真实的例子：混合正弦波
# 信号参数
sampling_rate = 100  # 采样率 (Hz)
T = 1.0              # 信号时长 (s)
N = int(sampling_rate * T) # 总采样点数
t = np.linspace(0.0, T, N, endpoint=False) # 时间轴

# 创建一个 10Hz 和 25Hz 的混合信号
freq1 = 10.0
amp1 = 0.8
freq2 = 25.0
amp2 = 0.5
x_complex = amp1 * np.sin(2 * np.pi * freq1 * t) + amp2 * np.sin(2 * np.pi * freq2 * t)

# 计算 FFT
X_complex = np.fft.fft(x_complex)

# 计算频率轴
# fftfreq 会生成 [0, 1, ..., N/2-1, -N/2, ..., -1] * (sampling_rate/N)
freqs = np.fft.fftfreq(N, 1 / sampling_rate)

# 计算振幅
# 结果是复数，取其绝对值得到大小
# 需要除以 N 来归一化，再乘以2（因为我们只看正频率部分，能量翻倍）
amplitudes = 2.0/N * np.abs(X_complex)

# --- 可视化 ---
# 只看正频率部分 (0 到 sampling_rate/2)
positive_indices = np.where(freqs >= 0)
positive_freqs = freqs[positive_indices]
positive_amplitudes = amplitudes[positive_indices]

plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(t, x_complex)
plt.title("时域信号 (Time Domain Signal)")
plt.xlabel("时间 (s)")
plt.ylabel("振幅")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.stem(positive_freqs, positive_amplitudes) # 使用杆状图更清晰
plt.title("频域信号 (Frequency Domain - FFT)")
plt.xlabel("频率 (Hz)")
plt.ylabel("振幅")
plt.xlim(0, sampling_rate / 2) # 只显示到奈奎斯特频率
plt.grid(True)

plt.tight_layout()
plt.show()