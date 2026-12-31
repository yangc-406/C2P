from typing import List, Dict, Tuple
from beir.retrieval.search.lexical.elastic_search import ElasticSearch

class BM25:
    def __init__(
        self,
        index_name: str = "wiki", 
    ):
        self.max_ret_topk = 1000 
        self.index_name = index_name
        config = {
            'hostname': 'localhost',
            'index_name': index_name,
            'keys': {'title': 'title', 'body': 'txt'},
            'timeout': 100,
            'retry_on_timeout': True,
            'maxsize': 24,
            'number_of_shards': 'default',
            'language': 'english',
        }
        self.es = ElasticSearch(config)
        self.title_key = config['keys']['title']
        self.body_key = config['keys']['body']
        
    def lexical_search( 
        self,
        text: str, 
        top_hits: int, 
        skip: int = 0 
    ) -> List[str]: 
        req_body = {"query" : {"multi_match": { 
                "query": text, 
                "type": "best_fields", 
                "fields": [self.body_key, self.title_key], 
                "tie_breaker": 0.5 
                }}}
        
        res = self.es.es.search(
            search_type="dfs_query_then_fetch",
            index = self.index_name, 
            body = req_body, 
            size = skip + top_hits
        )
        
        hits = [] 
        
        for hit in res["hits"]["hits"][skip:]: 
            hits.append(hit['_source']['txt']) 
        
        return hits 

    def __call__(
        self, 
        qry: str,
        topk: int = 1,
    ):
        result = self.lexical_search( 
            text=qry, 
            top_hits=topk
        )
        return result
