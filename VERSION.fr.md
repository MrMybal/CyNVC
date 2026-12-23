# CyNVC 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md) · [MIT](LICENSE)

Le [projet CMake](CMakeLists.txt) déclare la version **0.1.0**. Ces notes décrivent les sources actuelles.

## Évolutions depuis la première implémentation

- Le moteur peut signaler les lumières déplacées, ajoutées ou supprimées. Le seuil minimal d’échantillonnage augmente temporairement pour observer à nouveau les lumières modifiées.
- Le volume couvert peut suivre la caméra. Son origine se règle en double précision pour les mondes étendus.
- Les requêtes CPU et l’entraînement réutilisent leur mémoire. Les passes GPU indirectes suivent le nombre d’éléments actifs et les vecteurs coopératifs gèrent jusqu’à 64 groupes.
- La bibliothèque partage le mécanisme d’import de CyNNL 0.4.2. La scène à plusieurs pièces et son moteur de rendu sont regroupés dans les cibles de test.

## Limites d’intégration

Les zones qui viennent d’apparaître peuvent garder d’anciennes prédictions jusqu’à réception de nouveaux échantillons. Vérifiez `insideWorldBox()` avant une requête ou un apprentissage. Hors du volume, le cache renvoie la prédiction du point le plus proche de la limite, parfois sans rapport avec le trajet réel de la lumière.

Consultez les exemples de la [référence technique en anglais](docs/TechnicalReference.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNVC/issues) pour les signalements en cours.
