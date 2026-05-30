import osmnx, networkx, numpy, utils, csv, math, pickle
from metro_counties import *
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.cluster import DBSCAN

#get road network within metropoiltan counties and save
def get_metro_counties(city, save=False):
	G = osmnx.graph_from_place(city[2], network_type='drive', retain_all=True)

	if save == True:
		with open("data/county_networks/%s.gpickle" % city[0], 'wb') as pickle_nx:
			pickle.dump(G, pickle_nx)
	return G

def discretize(G, city, distance): # distance indicated in miles
	xm = [city[1][0][1],city[1][0][1]]
	ym = [city[1][0][0],city[1][0][0]]
	for node in G.nodes():
		if G.nodes[node]['x'] < xm[0]:
			xm[0] = G.nodes[node]['x']
		if G.nodes[node]['x'] > xm[1]:
			xm[1] = G.nodes[node]['x']
		if G.nodes[node]['y'] < ym[0]:
			ym[0] = G.nodes[node]['y']
		if G.nodes[node]['y'] > ym[1]:
			ym[1] = G.nodes[node]['y']

	disx = math.floor((xm[1]-xm[0])/(distance/54.6))
	disy = math.floor((ym[1]-ym[0])/(distance/69))
	dx = (xm[1]-xm[0])/disx
	dy = (ym[1]-ym[0])/disy

	G_sub = []
	for i in range(0,disx*disy):
		G_sub.append([])

	x = [xm[0]+dx]
	y = [ym[0]+dy]
	for i in range(1,disx-1):
		x.append(x[i-1]+dx)
	x.append(xm[1]+.01)
	for i in range(1,disy-1):
		y.append(y[i-1]+dy)
	y.append(ym[1]+.01)

	for node in G.nodes():
		pos = [0,0]
		x1 = G.nodes[node]['x']
		found = False
		while found == False:
			if x1 < x[pos[0]]:
				found = True
			pos[0] += 1
		y1 = G.nodes[node]['y']
		found = False
		while found == False:
			if y1 < y[pos[1]]:
				found = True
			pos[1] += 1
		G_sub[disx*(pos[1]-1)+(pos[0]-1)].append(node)
	return G_sub, disx, disy


def remove_rural(G, city, rural_limit=15):
	G_sub, disx, disy = discretize(G, city, distance=12)

	# mark cells with more than 1000 nodes assigned to it as urban
	# check each node in nonurban cells for neighbors
	lat_mile = 0.01449276
	lon_mile = 0.01831502	
	remove = []
	for i in range(0,disx*disy):
		if numpy.size(G_sub[i]) < 1000:
			for n in G_sub[i]:
				count = 0
				break_flag = False
				x = [G.nodes[n]['x']-lon_mile, G.nodes[n]['x']+lon_mile]
				y = [G.nodes[n]['y']-lat_mile, G.nodes[n]['y']+lat_mile]
				for node in G_sub[i]:
					if break_flag == True:
						break
					if x[0] < G.nodes[node]['x'] < x[1]:
						if y[0] < G.nodes[node]['y'] < y[1]:
							count += 1
							if count > rural_limit:
								break_flag = True
				if i > disx: # avoid out of bounds
					for node in G_sub[i-disx]: #check cell immediately north
						if break_flag == True:
							break
						if x[0] < G.nodes[node]['x'] < x[1]:
							if y[0] < G.nodes[node]['y'] < y[1]:
								count += 1
								if count > rural_limit:
									break_flag = True
				if (disx*disy) - i > disx: # avoid out of bounds
					for node in G_sub[i+disx]: #check cell immediately south
						if break_flag == True:
							break
						if x[0] < G.nodes[node]['x'] < x[1]:
							if y[0] < G.nodes[node]['y'] < y[1]:
								count += 1
								if count > rural_limit:
									break_flag = True
				if i > 0: # avoid out of bounds
					for node in G_sub[i-1]: #check cell immediately west
						if break_flag == True:
							break
						if x[0] < G.nodes[node]['x'] < x[1]:
							if y[0] < G.nodes[node]['y'] < y[1]:
								count += 1
								if count > rural_limit:
									break_flag = True
				if i < disx*disy - 1: # avoid out of bounds
					for node in G_sub[i+1]: #check cell immediately east
						if break_flag == True:
							break
						if x[0] < G.nodes[node]['x'] < x[1]:
							if y[0] < G.nodes[node]['y'] < y[1]:
								count += 1
								if count > rural_limit:
									break_flag = True
				# if node has few neighbors, remove from dataset
				if count < rural_limit:
					remove.append(n)

	#remove rural nodes
	G1 = G.to_undirected()
	for node in G1.nodes():
		if node in remove:
			G.remove_node(node)
	G1 = G.to_undirected()
	components = sorted(networkx.connected_components(G1), key=len, reverse=True)
	G = G.subgraph(components[0])

	return G

def main_cluster(G, city, save=True, tol=600, minpts=4):
	G1 = G.to_undirected()
	lonlim = tol/110400
	latlim = tol/87360
	centers = []
	for c in city[1]:
		centers.append(osmnx.distance.nearest_nodes(G,c[1],c[0]))

	num = G.number_of_nodes()
	G_sub, disx, disy = discretize(G, city, distance=tol/1600)

	#create node list
	nodeList = []
	for node in G.nodes():
		nodeList.append(node)

	print('calculating distance matrix')
	counter = numpy.linspace(0, num, 21)
	counter_index = 1
	dist_matrix = lil_matrix((num,num))


	nodeCount = 0
	for i in range(0,disx*disy):
		index = [i-disx-1, i-disx, i-disx+1, i-1, i, i+1, i+disx-1, i+disx, i+disx+1]
		inRange = []
		for j in index:
			if -1 < j < disx*disy:
				for node in G_sub[j]:
					inRange.append(node)
		for node in G_sub[i]:
			xc = G.nodes[node]['x']
			yc = G.nodes[node]['y']
			#dist = [tol+1]*num
			for nodeIR in inRange:
				if node > nodeIR:
					dist = tol + 1
					if (abs(G.nodes[nodeIR]['x']-xc)<lonlim and abs(G.nodes[nodeIR]['y']-yc)<latlim):
						dist = networkx.dijkstra_path_length(G1, source=node, target=nodeIR, weight='length')
					if dist < tol:
						dist_matrix[nodeList.index(nodeIR),nodeList.index(node)] = dist
						dist_matrix[nodeList.index(node),nodeList.index(nodeIR)] = dist
			nodeCount += 1
			#print(nodeCount/num)


	#DBSCAN clustering
	print("dbscaning")
	db = DBSCAN(eps=tol, min_samples=minpts, metric='precomputed')
	cluster_labels = db.fit_predict(dist_matrix)

	#index nodes to clusters
	print("indexing")
	node_clusters = numpy.zeros((num, 2))
	node_clusters[:,0] = nodeList
	node_clusters[:,1] = cluster_labels


	print("finalizing main cluster")
	clusters =[]
	main_cluster = []
	for element in centers:
		cluster = cluster_labels[nodeList.index(element)]
		if cluster not in clusters:
			clusters.append(cluster)
			i = 0
			for label in cluster_labels:
				if label == cluster:
					main_cluster.append(nodeList[i])
				i += 1

	#search for innercity freeways
	G_sub, disx, disy = discretize(G, city, distance=1.2)
	coverage = []
	for sub in G_sub:
		if len(sub) != 0:
			urban = 0
			rural = []
			for node in sub:
				if node in main_cluster:
					urban += 1
				else:
					rural.append(node)
			coverage.append(urban/len(sub))
		else:
			coverage.append(0)

	for i in range(0,disx*disy):
		if coverage[i] < 1:
			urban = 0
			index = [i-disx-1, i-disx, i-disx+1, i-1, i, i+1, i+disx-1, i+disx, i+disx+1]
			for j in index:
				if -1 < j < disx*disy:
					if coverage[j] > 0.5:
						urban +=1 
			if urban > 2:
				for node in G_sub[i]:
					if node not in main_cluster:
						main_cluster.append(node)

	#G1 = G.to_undirected()
	#for node in G1.nodes():
	#	if node not in main_cluster:
	#		G.remove_node(node)

	G = G.subgraph(main_cluster)
	G1 = G.to_undirected()
	components = sorted(networkx.connected_components(G1), key=len, reverse=True)
	G = G.subgraph(components[0])

	#if save == True:
	#	with open("metro_networks/%s.gpickle" % city[0], 'wb') as pickle_nx:
	#			pickle.dump(G, pickle_nx)

	return G


	#G = ox.get_largest_component(G, strongly=True)
	#nx.write_gpickle(G, "metro_networks/%s.gpickle" % city[0])
	#nx.write_gpickle(G, "metro_networks/%s.gpickle" % city[0])

