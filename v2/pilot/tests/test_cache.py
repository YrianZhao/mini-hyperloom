import itertools,unittest,math,json
from mh2.cache_cpu import ALL,LEGAL,CONTROL,ordering,expense,groups,trace,upper,bounds
from mh2.cache_reference import blocks,block_keys,radix
from mh2.cache_agent import action,select,messages,seen_codes,jobs,MODELS,LEVELS

class CacheTest(unittest.TestCase):
    def test_universe(self):
        self.assertEqual((len(ALL),len(LEGAL)),(4096,888))
        seq=set()
        for code in ALL:
            o=ordering(code)
            self.assertEqual(sorted(o),list(range(24)))
            self.assertEqual(expense(code),sum(max(0,k-x) for k,x in enumerate(o)))
            seq.add(tuple(o))
        self.assertEqual(len(seq),len(ALL))
    def test_two_traces(self):
        # Two documents recur after one unrelated request, then an early split.
        seq=[dict(ids=[p]*1500+[j]*36) for j,p in enumerate((5,6,5,7,5),10)]
        self.assertEqual(blocks(block_keys(seq),range(5),3072),[0,0,1488,0,1488])
        self.assertEqual(radix(bounds(seq,1),range(5),3072),[0,0,1500,0,1500])
        seq[2]['ids'][1]=222
        self.assertEqual(radix(bounds(seq,1),range(5),3072)[2],1)
        self.assertEqual(blocks(block_keys(seq),range(5),3072)[2],0)
    def test_only_one_new_tool(self):
        def result(code):
            return dict(finish='tool_calls',tools=[dict(id='q',function=dict(name='test_order',arguments=json.dumps({'code':code})))])
        r=result('0021')
        good=action(r,[])
        self.assertTrue(good['valid'])
        h=[(r,good)]
        for q in ('7777','0000','0021',21,'00000','Ü145','0008',None):
            self.assertFalse(action(result(q),h)['valid'])
        self.assertFalse(action(dict(r,finish='length'),[])['valid'])
        self.assertFalse(action(dict(r,tools=r['tools']*2),[])['valid'])
        case={'waves':['ABCDEF']*4,'hits':{'0000':[0]*24,'0021':[533]*24,'0022':[866]*24},'capacity':3840,'engine':'v'}
        self.assertEqual(select(case,h),'0021')
        for mode in ('adaptive','delayed'):
            x=messages(case,mode,h)
            output=[json.loads(v['content']) for v in x if v['role']=='tool']
            self.assertEqual(len(output),1)
            self.assertEqual('hits' in output[0],mode=='adaptive')
            self.assertNotIn('866',json.dumps(x))
    def test_matrix(self):
        all_jobs=jobs([str(i) for i in range(16)])
        self.assertEqual(len(set(all_jobs)),192)
        self.assertTrue(all(m in MODELS and e in LEVELS for _,m,e,_ in all_jobs))
        self.assertEqual(sum(x[-1]=='delayed' for x in all_jobs),48)
if __name__=='__main__':unittest.main()
