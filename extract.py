import osmnx, networkx, numpy, utils, pickle
from metro_counties import *

city = desmoines

G0 = utils.get_metro_counties(city, save=True) # define county network
G1 = utils.remove_rural(G0, city) # remove large regions of 
G_metro = utils.main_cluster(G1, city, save=True) # find main cluster, define metropolitan graph

fig, ax = osmnx.plot_graph(G_metro, node_size=0)