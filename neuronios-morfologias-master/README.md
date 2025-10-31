<h1 align = "center"> Neuronios-Morfologias | btmorph_v3 </h1>
Sistema Inteligente para Classificação Automática de Neurônios e Geração de Morfologias Neuronais Realísticas utilizando Deep Learning

Tendo como objetivos: Analisar a correlação entre o desempenho das arquiteturas investigadas, os diferentes
tipos de representação das células neuronais e as anotações realizadas por patologistas
clínicos. E também, analisar o impacto da hiperparametrização nas arquiteturas investigadas;

<p align="center">
 <a href="#Instalação">Instalação</a> •
 <a href="#Representação-dos-Dados">Representação dos Dados</a> • 
 <a href="#Distribuição-Morfométrica">Distribuição Morfométrica</a> • 
 <a href="#Exemplo">Exemplo</a> • 
</p>

# Instalação
### Requisitos de Software
O projeto, pode ser vizualisado em sistema Linux, com auxílio do gerenciador de pacotes [Anaconda](https://docs.continuum.io/anaconda/install/).

A seguir, alguns comandos escritos em caixas que precisam ser inseridos em seu terminal, para instalação do Python(3.8), das bibliotecas requeridas e a clonagem do repositório.

###  Linux:
A maioria das distribuições Linux contém versões desses pacotes em seu gerenciador de pacotes que podem ser prontamente instaladas.
 - python> 3.8
 - pip 3
 - requirements.txt

1) Instale o Python3 em sistemas ** Debian / Ubuntu ** :
		
		apt-get install python3 python3-pip
    
2) Crie um repositório na sua máquina:

      	conda create -n neuro python=3.8
    
3) Crie um arquivo requirements.txt contendo:

        matplotlib~=3.4.2
        numpy~=1.19.5
        sklearn~=0.0
        tensorflow~=2.6.0 
        shuffle
        sequential 
        Keras~=2.6.0
        scipy~=1.7.1  
        scikit-learn~=0.24.2 
        opencv-python
  
4) Instalação de requerimentos:

        pip install -r requirements.txt
	
5) Por fim, a clonagem do repositório:
		
		git clone https://github.com/jacobjr/neuronios-morfologias.git

# Representação dos Dados
Os neurônios não apenas se parecem com galhos de árvores, mas sua estrutura é matematicamente uma estrutura de árvore porque eles podem ser representados como gráficos acíclicos. Mais precisamente, ao ignorar as células somáticas, um neurônio é uma árvore binária. Esta é uma árvore com no máximo dois filhos em qualquer nó, assim contém ponteiros para o pai (:code: `get_parent`) e seus filhos (:code: `get_children`) . Portanto, a estrutura de dados em árvore fornece uma representação intuitiva da morfologia e pode ser facilmente detectada para calcular características morfológicas.

# Distribuição Morfométrica
A entrada é uma representação digital de uma morfologia neuronal no formato SWC. Este é o formato de fato atual também usado no banco de dados .org do [site](http://neuromorpho.org/) da NeuroMorpho.org com curadoria. Espera-se usar o formato SWC padronizado que segue a descrição de soma de três pontos. A análise é baseada em todo o neurônio, mas as subárvores podem ser analisadas seletivamente com base no valor do campo do tipo SWC.

## Características Morfométricas
- tamanho total: comprimento total da neurite
- número de hastes
- número de pontos de ramificação
- número de pontos terminais
- largura (sem translação; coordenadas absolutas; extensão potencial ao longo dos primeiros 3 componentes principais)
- altura e profundidade
- grau máximo de neuritos
- ordem máxima de neuritos
- assimetria de partição
- comprimento do caminho do segmento (entrada) - vetorial
- comprimento euclidiano do segmento (entrada) - vetorial
- contração (euclidiana / caminho; entrada) - vetorial
- grau de neuritos - vetorial
- partição assimétrica - vetorial
- Nuvens: salve as coordenadas x, y, z para análise de histogramas post-hoc ou outras propriedades escalares (por exemplo, momentos) ou vetoriais (por exemplo, PCA)
