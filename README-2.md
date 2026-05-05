# KLIK — Kido Learning with Intelligent Knowledge

Plataforma web interactiva que permite a niños de preescolar practicar la escritura de números y recibir retroalimentación instantánea mediante una red neuronal convolucional (CNN).

## Demo en vivo
👉 **[klik-app.github.io](https://tu-usuario.github.io/klik)** *(actualizar con tu URL)*

## Stack tecnológico
- **Frontend:** HTML5 + Tailwind CSS
- **Inteligencia Artificial:** TensorFlow.js (inferencia en el navegador)
- **Modelo:** CNN entrenada con datos tipo MNIST (421K parámetros)
- **Despliegue:** GitHub Pages (100% estático, sin servidor)

## Arquitectura del modelo
```
Input (28×28×1)
→ Conv2D(32, 3×3, relu) + MaxPool
→ Conv2D(64, 3×3, relu) + MaxPool
→ Flatten → Dense(128, relu) → Dropout(0.3)
→ Dense(10, softmax)
```
Entrenado por 8 épocas · ~99% de precisión en test.

## Estructura del repositorio
```
klik/
├── index.html          ← App completa (Tailwind + TF.js)
├── public/
│   └── model/
│       ├── model.json              ← Arquitectura de la red
│       └── group1-shard1of1.bin    ← Pesos entrenados (1.6 MB)
├── model/
│   ├── train.py        ← Script de entrenamiento (Python/TF)
│   └── klik_model.keras
└── README.md
```

## Cómo ejecutar localmente
```bash
git clone https://github.com/tu-usuario/klik
cd klik
python3 -m http.server 8080
# Abrir http://localhost:8080
```

## Cómo entrenar el modelo desde cero
```bash
pip install tensorflow tensorflowjs
python3 model/train.py
```

## Despliegue en GitHub Pages
1. Subir todo a un repositorio de GitHub
2. Ir a Settings → Pages → Source: `main` branch, carpeta `/root`
3. La app quedará disponible en `https://tu-usuario.github.io/klik`

## Equipo
- Kevin Gerardo Monroy Hernández
- Raymond Bustos Perez
- Ricardo Franco Alvarado Martínez
- Luis Enrique Arreola Silva

**FIME — UANL | Pensamiento Creativo | 2026**
