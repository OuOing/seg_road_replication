"""Count newly connected cross-reference-component pairs after contraction.

Exact for the supplied fixed matched-node population and baseline components;
not a shortest-distance or whole-network correctness measure.
"""


class ConnectivityDamageCounter:
    def __init__(self,count,matched_components,reference_components,node_ids):
        if not len(matched_components)==len(reference_components)==len(node_ids):
            raise ValueError('Matched populations must align')
        if len(set(node_ids))!=len(node_ids):
            raise ValueError('Original GT node IDs must be unique')
        self.parent=list(range(count))
        self.size=[1]*count
        self.labels=[{} for _ in range(count)]
        self.witness=[{} for _ in range(count)]
        self.total=[0]*count
        self.new_pairs=0
        for component,label,node in zip(matched_components,reference_components,node_ids):
            component,label,node=int(component),int(label),int(node)
            if not 0<=component<count:
                raise ValueError('Matched component outside universe')
            self.labels[component][label]=self.labels[component].get(label,0)+1
            self.witness[component].setdefault(label,node)
            self.total[component]+=1

    def find(self,node):
        while self.parent[node]!=node:
            self.parent[node]=self.parent[self.parent[node]]
            node=self.parent[node]
        return node

    def link(self,first,last):
        a,b=self.find(int(first)),self.find(int(last))
        if a==b:
            return 0,None
        same=sum(number*self.labels[b].get(label,0) for label,number in self.labels[a].items())
        added=self.total[a]*self.total[b]-same
        example=None
        if added:
            for label,node in self.witness[a].items():
                other=next((other_node for other_label,other_node in self.witness[b].items() if other_label!=label),None)
                if other is not None:
                    example=(node,other)
                    break
            if example is None:
                raise AssertionError('Positive damage count lacks a witness')
        if self.size[a]<self.size[b]:
            a,b=b,a
        self.parent[b]=a
        self.size[a]+=self.size[b]
        self.total[a]+=self.total[b]
        for label,number in self.labels[b].items():
            self.labels[a][label]=self.labels[a].get(label,0)+number
            self.witness[a].setdefault(label,self.witness[b][label])
        self.labels[b].clear();self.witness[b].clear()
        self.new_pairs+=added
        return added,example
