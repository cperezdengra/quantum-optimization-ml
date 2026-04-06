from sklearn.ensemble import RandomForestRegressor
import numpy as np
import networkx as nx

class MLModel:
    def __init__(self):
        self.model = RandomForestRegressor()
        self._train_model()

    def _train_model(self):
        # Datos simulados: [feature_vector] => [theta, gamma]
        X = np.random.rand(100, 5)
        y = np.random.rand(100, 2)  # theta y gamma
        self.model.fit(X, y)

    def predict_params(self, graph):
        features = self._extract_features(graph)
        prediction = self.model.predict([features])[0]
        return prediction[0], prediction[1]

    def _extract_features(self, graph):
        return [
            graph.number_of_nodes(),
            graph.number_of_edges(),
            nx.density(graph),
            nx.average_clustering(graph),
            nx.average_node_connectivity(graph)
        ]