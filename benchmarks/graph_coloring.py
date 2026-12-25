"""Black-box categorical coloring score from local DIMACS simple graphs."""
import hashlib
from pathlib import Path
import torch
from .qubo import validate_solutions


class GraphColoring:
    maximize = True

    def __init__(self, path, colors, n=None):
        if type(colors) is not int or not 2 <= colors <= 256:
            raise ValueError('Graph Coloring requires 2 <= colors <= 256')
        path = Path(path)
        raw = path.read_bytes()
        header, edges = None, []
        for number,line in enumerate(raw.decode('utf-8-sig').splitlines(),1):
            fields = line.split()
            if not fields or fields[0]=='c':
                continue
            try:
                if fields[0]=='p' and len(fields)==4 and fields[1] in ('edge','edges') and header is None:
                    header = tuple(map(int,fields[2:]))
                    if header[0]<1 or header[1]<0:
                        raise ValueError()
                elif fields[0]=='e' and len(fields)==3 and header is not None:
                    u,v = map(int,fields[1:])
                    if not (1<=u<=header[0] and 1<=v<=header[0]) or u==v:
                        raise ValueError()
                    edges.append((u-1,v-1))
                else:
                    raise ValueError()
            except ValueError as error:
                raise ValueError(f'Invalid simple-graph DIMACS record at line {number}') from error
        if header is None or len(edges)!=header[1] or len(set(edges))!=len(edges):
            raise ValueError('DIMACS requires a header and exactly the declared distinct edge records')
        # Some DIMACS files list both directions of every undirected edge.
        directed = set(edges)
        undirected = {tuple(sorted(edge)) for edge in edges}
        if len(undirected)!=len(edges):
            if len(edges)!=2*len(undirected) or any((v,u) not in directed for u,v in directed):
                raise ValueError('DIMACS edge records must be unique undirected edges or symmetric pairs')
        edges = sorted(undirected)
        if n is not None and header[0]!=n:
            raise ValueError(f'Graph has {header[0]} vertices, differs from --n {n}')
        self.dimension,self.alphabet_size = header[0],colors
        self.action_sizes = (colors,)*self.dimension
        self._edges = torch.tensor(edges,dtype=torch.long).reshape(-1,2)
        self.instance_id = f'coloring-{path.stem}-c{colors}'
        self.instance_metadata = dict(source=str(path.resolve()),sha256=hashlib.sha256(raw).hexdigest(),
            vertices=self.dimension,edges=len(edges),colors=colors,encoding='zero-based-categorical',
            convention='negative-monochromatic-edge-count',conflict_free_score=0)

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X,self.dimension,self.alphabet_size)
        edges = self._edges.to(X.device)
        return -(X[:,edges[:,0]]==X[:,edges[:,1]]).sum(1).double()
