from gesturex.seal import seal
import pytest

def test_subject_disjoint(tmp_path):
    rows=[]
    for i in range(10):
        for bg in ['clean','clutter','moving']:
            p=f'{i}-{bg}.mp4'; (tmp_path/p).write_text(p); rows.append(dict(path=p,subject=str(i),label='palm',background=bg,source='fixture'))
    result=seal(rows,tmp_path); groups=list(map(set,result['subjects'].values()))
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]); assert len(result['clips'])==30
    with pytest.raises(ValueError,match='duplicate'): seal(rows+[rows[0]],tmp_path)
