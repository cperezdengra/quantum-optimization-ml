# Quantum Optimization with Machine Learning

Este proyecto muestra cómo resolver un problema de optimización combinatoria (específicamente **MaxCut**) con un enfoque híbrido usando computación cuántica (**QAOA** con Qiskit 1.0.x) y Machine Learning (Random Forest con **scikit-learn**).

## Marco Matemático

El objetivo del problema **MaxCut** es particionar los nodos de un grafo $G=(V, E)$ en dos conjuntos separados, tal que la suma de los pesos de las aristas que conectan ambos conjuntos sea maximizada. 

### Modelo Matemático (QUBO)
Para variables binarias $x_i \in \{0, 1\}$, indicar a qué partición pertenece el nodo $i$. La función objetivo de MaxCut que se desea **maximizar** es:
$$ \max_{x} \sum_{(i,j) \in E} w_{i,j} (x_i + x_j - 2x_i x_j) $$

Este problema se relaja y se formula típicamente usando el modelo de espines de Ising ($Z_i \in \{-1, +1\}$), dando origen a un Hamiltoniano de coste:
$$ H_C = \frac{1}{2} \sum_{(i,j) \in E} w_{i,j} (1 - Z_i Z_j) $$

### Quantum Approximate Optimization Algorithm (QAOA)
El algoritmo QAOA aplica alternadamente un operador asociado al Hamiltoniano de coste espacial $H_C$ dependiente del parámetro $\gamma$, y un operador de mezcla (Mixer Hamiltonian) $H_M = \sum_i X_i$ dependiente de $\beta$:
$$ |\psi(\vec{\gamma}, \vec{\beta})\rangle = U_M(\beta_p) U_C(\gamma_p) ... U_M(\beta_1) U_C(\gamma_1) |+\rangle^{\otimes n} $$

En lugar de empezar aleatoriamente la optimización variacional para encontrar $\gamma$ y $\beta$, un modelo de **Machine Learning** (`RandomForestRegressor`) simula predecir un punto inicial heurístico extraído del análisis de las topologías del grafo (densidad, clústers y conectividad) para asistir al motor de COBYLA acelerando la convergencia.

## Estructura y Tecnologías
- **`optimizer.py`:** Generación de la instancia `Maxcut` y abstracción de la ejecución `QAOA` usando las nuevas primitivas de **Qiskit 1.0**.
- **`ml_model.py`:** Extracción de features predictivos topológicos empleando **NetworkX** para proponer $\gamma, \beta$.
- **`utils.py`:** Utilidades para renderización silenciosa o "headless" de los grafos.
- **`main.py`:** Script principal para orquestar e instanciar la simulación de manera unificada.

## Instalación

1. Clona el repositorio:
```bash
git clone https://github.com/tuusuario/quantum-optimization-ml.git
cd quantum-optimization-ml
```

2. Crea tu entorno virtual y prepáralo:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -U -r requirements.txt
```

## Ejecución Demostrativa

Para poner a prueba el QAOA model localmente, simplemente ejecuta:
```bash
python main.py
```

Al invocarlo se formará y analizará un grafo algorítmicamente. El programa te informará de las siguientes salidas por consola:
```text
Grafo generado con 6 nodos y 8 aristas.
Parámetros predichos por ML: gamma = 0.5472, beta = 0.4628
Resultado QAOA:
  x* = [1. 0. 0. 1. 1. 1.]
  f(x*) = 6.0000
  estado óptimo: SolutionSample(x=array([1., 0., 0., 1., 1., 1.]), fval=np.float64(6.0), probability=0.0013055801391601562, status=<OptimizationResultStatus.SUCCESS: 0>)
```

*Donde:*
- **$x^*$**: Identifica la partición final de los vértices entre los 2 grupos ($[1,0]$).
- **$f(x^*)$**: Indica el coste máximo que se ha logrado cortar (*Max cut value*).

> **Nota:** La ejecución guarda un esquema o snapshot visual de los nodos creados por defecto en `graph.png` en la raíz de la carpeta de trabajo, sin necesidad de visualizador en ventana ni deteniendo asiduamente el flujo continuo de ejecución de la terminal.
