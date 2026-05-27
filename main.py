"""
Atividade 02 - Processamento de Imagens com Fourier e Filtros
Aluno: [Seu Nome Aqui]
Disciplina: Processamento de Imagens
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def processar_imagem_fourier(image_path):
    """
    Carrega a imagem, aplica a Transformada de Fourier, cria e aplica
    três filtros obrigatórios (Passa-Baixa, Passa-Alta, Rejeita-Banda)
    e exibe os resultados em uma única imagem composta.
    """
    
    # --- 1. Carregamento da Imagem ---
    # Carregar como escala de cinza para análise de frequência
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Erro ao carregar a imagem em: {image_path}")
    
    # Converter para float32 para maior precisão nos cálculos da Fourier
    img_float32 = np.float32(img)

    # --- 2. Transformada de Fourier ---
    # Computar a Transformada Discreta de Fourier 2D (DFT)
    dft = np.fft.fft2(img_float32)
    
    # Rotacionar o espectro para centralizar a frequência zero
    dft_shift = np.fft.fftshift(dft)
    
    # Para visualização, calcular o espectro de magnitude e usar escala logarítmica
    # (Usamos log para ver detalhes de baixa e alta frequência)
    magnitude_spectrum = 20 * np.log(1 + np.abs(dft_shift))
    
    # Normalizar o espectro para visualização em 8 bits
    magnitude_spectrum_vis = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # --- 3. Criação de Máscaras para Filtros ---
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2  # Coordenadas do centro (frequência zero)
    Y, X = np.ogrid[:rows, :cols]
    dist_sq = (X - ccol)**2 + (Y - crow)**2  # Matriz de distâncias quadradas do centro

    # -- 3.1. Filtro Ideal Passa-Baixa (Suavização) --
    cutoff_lpf = 50  # Raio de corte
    mask_lpf = np.zeros((rows, cols), np.uint8)
    mask_lpf[dist_sq <= cutoff_lpf**2] = 1  # Permite frequências baixas (dentro do círculo)

    # -- 3.2. Filtro Ideal Passa-Alta (Realce de Bordas) --
    cutoff_hpf = 50  # Raio de corte (igual para comparação direta)
    mask_hpf = np.ones((rows, cols), np.uint8)
    mask_hpf[dist_sq <= cutoff_hpf**2] = 0  # Bloqueia frequências baixas (buraco no centro)

    # -- 3.3. Filtro Ideal Rejeita-Banda (Manipulação Seletiva) --
    cutoff_brf_inner = 20  # Raio interno da banda
    cutoff_brf_outer = 60  # Raio externo da banda
    mask_brf = np.ones((rows, cols), np.uint8)
    # Bloqueia apenas a banda entre r_inner e r_outer
    mask_brf[(dist_sq >= cutoff_brf_inner**2) & (dist_sq <= cutoff_brf_outer**2)] = 0

    # --- 4. Aplicação dos Filtros e Transformada Inversa ---
    
    # Aplicar Filtro Passa-Baixa
    dft_lpf = dft_shift * mask_lpf
    img_lpf = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_lpf)))
    img_lpf_vis = cv2.normalize(img_lpf, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Aplicar Filtro Passa-Alta
    dft_hpf = dft_shift * mask_hpf
    img_hpf = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_hpf)))
    img_hpf_vis = cv2.normalize(img_hpf, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Aplicar Filtro Rejeita-Banda
    dft_brf = dft_shift * mask_brf
    img_brf = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_brf)))
    img_brf_vis = cv2.normalize(img_brf, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # --- 5. Visualização Composta (Composite Result) ---
    # Criar uma grade 2x4 com Matplotlib para exibir todas as etapas
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 4, figure=fig)

    # Títulos em Português conforme a atividade
    titles = [
        "1. Imagem Original (image_0.png)",
        "2. Espectro de Fourier (Magnitude)",
        "3. Máscara Filtro Passa-Baixa (r=50)",
        "4. Resultado Passa-Baixa (Suavização)",
        "5. Máscara Filtro Passa-Alta (r=50)",
        "6. Resultado Passa-Alta (Realce de Bordas)",
        "7. Máscara Rejeita-Banda (r_int=20, r_ext=60)",
        "8. Resultado Rejeita-Banda (Manipulação de Textura)"
    ]

    # Imagens para exibir
    images_to_show = [
        img, magnitude_spectrum_vis,
        mask_lpf * 255, img_lpf_vis,
        mask_hpf * 255, img_hpf_vis,
        mask_brf * 255, img_brf_vis
    ]

    for i in range(8):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        # Usar cmap='gray' para garantir a exibição correta de imagens em tons de cinza e máscaras
        ax.imshow(images_to_show[i], cmap='gray')
        ax.set_title(titles[i], fontsize=12)
        ax.axis('off')

    plt.tight_layout()
    # Salvar o resultado composto para o repositório
    output_filename = "resultado_composto.png"
    plt.savefig(output_filename, bbox_inches='tight', pad_inches=0.1)
    print(f"Resultado composto salvo como: {output_filename}")
    # plt.show() # Descomente para ver a janela ao rodar localmente

if __name__ == "__main__":
    # Certifique-se de que o arquivo 'image_0.png' está na mesma pasta.
    processar_imagem_fourier("image_0.png")