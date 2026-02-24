# Qu'est ce que CNN

CNN (Convolution Neurons Network) est un modèle d'apprentissage visuel par image. 
Son utilité dans la SAE est de détecté la présence d'un cylindre et/ou d'un cube sur une image, nous dit ce qu'il y a dessus et entoure ces objets avec un rectangle. 
Sur chaque image, il peut y avoir :
- rien du tout 
- un cylindre
- un cube
- ou les deux en même temps

On ne doit pas expliquer à CNN ce qu'est un cube. On lui montre des images et on donne la bonne réponse (là où se trouve le cube).
A force d'entrainement, il reconnaîtra le cube de lui même (comme un enfant à qui on répète 100 fois ce qu'est un cube)


# 3 étapes pour que le CNN apprenne


## Objet ou pas

Il doit savoir dire si il y'a une forme sur une image ou non. 
On peut voir ça comme un tableau de vérité : 

| Cylindre | Cube | Situation        |
|----------|------|------------------|
| non      | non  | rien             |
| oui      | non  | cylindre seul    |
| non      | oui  | cube seul        |
| oui      | oui  | les deux         |

## Où est l'objet ?

Si il y'a un objet, alors on trace un rectangle autour.
On regarde 4 valeurs : 
- Sa position x
- Sa position y
- Sa largeur
- Sa longueur

Donc le programme doit dire par exemple :
“le cube est ici, et il fait cette taille”

## Gérer le cas où aucun objet est présent

Si il n'y a ni cube ni cylindre, alors le programme ne doit pas créer de rectangle dans le vide.

# Mesure de l'erreur (Loss)

## Perte 1 : Présence d'objets ou non ?

Il détecte un cube alors qu'il n'y a rien
Il ne détecte rien alors qu'il y'a un cube

Le but de ce loss est de corriger ça.

## Perte 2 : Se trompe-t-il sur le rectangle ?

Il positionne le rectangle au mauvais endroit 
Il est trop grand
Il est trop petit

# Les étapes de Train / Eval / Test

## Train

Le train (entrainement) et l'étape dans laquelle il apprend.
Il fait des erreurs 

## Eval

Ici, on surveille que le CNN n'apprenne pas par coeur un schémas auquel cas il ne serait pas capable de détecter autre chose de différent.
On regarde donc si il y'a vraiment une amélioration.

## Test

On regarde avec de nouvelles images 
On note le modèle finale
ET on le compare avec YOLO (normalement il est sensé être < ou = à YOLO)

# Early Stopping

C'est un cas où le CNN devient très bon sur l'etape du Training mais est nul sur l'évaluation.
Cela singifie qu'il a appris par coeur. Dans ces cas là on effectue un arrêt automatique et on garde la meilleure version

