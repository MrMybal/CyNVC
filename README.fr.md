<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Référence technique (EN)</a><br>
      <a href="https://github.com/MrMybal/CyNVC">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Visibility Cache</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>À compiler</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNVC</h1>

**CyNVC** aide le moteur de rendu à choisir une lumière à échantillonner quand des murs ou des objets en masquent une grande partie. Un petit réseau apprend à partir des rayons d’ombre déjà tracés par le moteur et actualise ses prédictions quand la scène change.

> **0.1.0** · Le cache apprend pendant le rendu. Le moteur trace toujours le rayon d’ombre retenu. Consultez les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNVC/issues).

| Vue de référence avec la porte ouverte et 1 024 lumières | Visibilité estimée vers la pièce derrière la porte |
|:---:|:---:|
| [![Vue de référence avec la porte ouverte et 1 024 lumières](assets/screenshots/gt_1024lights_door_open.png)](assets/screenshots/gt_1024lights_door_open.png) | [![Visibilité estimée vers la pièce derrière la porte](assets/screenshots/visibility_heatmap.png)](assets/screenshots/visibility_heatmap.png) |

## Comment le cache guide un rayon d’ombre

Pour chaque point à éclairer, estimez la visibilité des lumières candidates. Lors du tirage, conservez un poids minimal positif. Tracez un rayon d’ombre vers la lumière retenue, appliquez le poids du réservoir puis réutilisez la visibilité observée pour l’entraînement.

- **Lumières mobiles.** `LightPos` représente chaque lumière par sa position. Activez le suivi et appelez `notifyLightChanged()` ou `notifyLightRemoved()` lorsque la scène change.
- **Groupes de lumières.** `LightCluster` prédit la visibilité de 64 groupes au maximum en une évaluation. L’entraînement utilise uniquement l’observation du groupe échantillonné.
- **Mondes étendus.** `moveWorldBox()` conserve les connaissances de la région commune quand la caméra se déplace. `setOrigin()` permet d’utiliser des coordonnées relatives à la caméra.

---

## Installation

Compilez les sources avec un compilateur C++20, CMake 3.23 ou plus récent et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. La version CPU fonctionne sans GPU, Vulkan ni Slang.

Placez [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) dans un dossier voisin.

## Sources, compilation et bibliothèques nécessaires

### Compiler et tester sur CPU

Partez d’un dossier vide. Si vous avez déjà CyNNL, ignorez la première commande et indiquez son dossier dans `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNVC.git
cd CyNVC
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNVC_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Essayer la scène de la porte mobile

```sh
./build/cpu/cynvc-tests-cpu "--test-case=CPU online learning*"
```

Ce test CPU suit l’ouverture d’une porte dans une scène à plusieurs pièces. Il vérifie l’adaptation des estimations de visibilité et mesure la variance de l’éclairage échantillonné. Aucun modèle préentraîné n’est nécessaire.

### Intégrer la bibliothèque au moteur

Liez `cynvc::core` pour appeler `CpuNvcSession::queryVisibility` et `trainStep`. Pour le calcul GPU, liez `cynvc::vk` et importez `cynvc` dans Slang. La scène à plusieurs pièces est fournie avec les tests.

<details>
<summary><strong>Compiler la version Vulkan facultative</strong></summary>

Utilisez un périphérique et un pilote Vulkan 1.3 ou ultérieur offrant les fonctions nécessaires au mode choisi. Ajoutez `slangc` au `PATH` ou indiquez son exécutable dans `CYNNL_SLANGC_PATH`. Les commandes ci-dessous désactivent le téléchargement automatique du compilateur.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNVC_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

La bibliothèque intègre le SPIR-V par défaut. Utilisez `-DCYNVC_EMBED_SPIRV=OFF` pour charger les fichiers de shaders à l’exécution.

</details>

---

## Licence

CyNVC est distribué sous [licence MIT](LICENSE). Conservez les mentions de copyright et d’autorisation lors de la redistribution du code.

### Bibliothèques et outils

| Composant · source | Licence · texte | Rôle et périmètre |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution des réseaux sur CPU et, en option, sur Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OU MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Déclarations Vulkan pour la compilation GPU. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargement des fonctions Vulkan pour le GPU. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Suites de tests uniquement. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compile les shaders GPU en SPIR-V pendant la construction. |

## Références et liens

- [Référence technique, exemples et mesures (EN)](docs/TechnicalReference.md)
- [Session CPU](include/cynvc/core/cpu_session.hpp)
- [Poids d’échantillonnage](include/cynvc/core/wrs.hpp)
- [Session Vulkan](include/cynvc/vk/session.hpp)
- [Exemple d’apprentissage en ligne](tests/cpu/test_cpu_session.cpp)
- [Module Slang public](shaders/public/cynvc.slang)
- [Notices des dépendances de CyNNL](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Notes de version](VERSION.fr.md)
- [Dépôt GitHub](https://github.com/MrMybal/CyNVC)
- [Issues](https://github.com/MrMybal/CyNVC/issues)
