# Cancer Detection CNN

Projeto de **Deep Learning com Redes Neurais Convolucionais (CNN)** para classificação de imagens médicas, identificando a presença ou ausência de padrões associados ao câncer.

## Objetivo
Desenvolver um modelo capaz de classificar imagens em:
- Positivo (câncer)
- Negativo (normal)

## Tecnologias e Técnicas
- **Linguagem**: Python 3.10+
- **Deep Learning**: TensorFlow, Keras
- **Visão Computacional**: OpenCV (`cv2`)
- **Processamento/Análise**: Numpy, Scikit-learn
- **Técnicas de Regularização**: Batch Normalization, Dropout (Prevenção de Overfitting)
- **Otimização**: Callback de Early Stopping, Data Augmentation

## Arquitetura do Projeto

```bash
├── models/
├── src/
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Como Executar o Projeto

**1. Instalar as Dependências:**
Recomenda-se criar um ambiente virtual (venv).
```bash
pip install -r requirements.txt
```

**2. Organizando o Dataset:**
Adicione suas pastas de imagens em `data/train/` seguindo a nomenclatura suportada nos finais string: `...pos.png`, `...neg.png`.

**3. Treinando a CNN:**
Essa ação vai gerar os pesos ajustados para detecção em `models/cancer_model.keras`.
```bash
python src/train.py
```

**4. Realizando um Diagnóstico (Predição):**
Execute o pipeline visual de inferência passando a fotografia.
```bash
python src/predict.py data/test/foto.jpg
```

## Exemplos de Inferência

```json
Caminho da imagem: data/test/p5.png
Diagnóstico: Positivo (Cancer)
Confiança: 99.93%
```

```json
Caminho da imagem: data/test/n3.png
Diagnóstico: Negativo (Normal)
Confiança: 99.12%
```

## Observações
- O modelo foi treinado com imagens redimensionadas para 40x40 pixels
- Utiliza Data Augmentation para melhorar generalização
- Inclui Early Stopping para evitar overfitting