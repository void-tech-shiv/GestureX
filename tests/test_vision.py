from gesturex.vision import digest,build_dataset,verified_dataset
import csv,pytest

def test_dataset_seal(tmp_path):
    root=tmp_path/'data'; (root/'images').mkdir(parents=True);(root/'labels').mkdir()
    rows=[]
    for split in ('train','val','test'):
        for bg in ('clean','clutter','moving'):
            name=f'{split}-{bg}';(root/'images'/f'{name}.jpg').write_bytes(name.encode());(root/'labels'/f'{name}.txt').write_text('0 0.5 0.5 0.4 0.4\n')
            rows.append(dict(path=f'images/{name}.jpg',subject=split,split=split,background=bg))
    m=tmp_path/'manifest.csv'
    def save():
        with m.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save();out=tmp_path/'sealed';build_dataset(m,root,out,{0:'palm'});assert len(verified_dataset(out/'dataset.yaml')['records'])==9
    (root/'images'/'train-clean.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'): verified_dataset(out/'dataset.yaml')
    rows[-1]['subject']='train';save()
    with pytest.raises(ValueError,match='disjoint'): build_dataset(m,root,out,{0:'palm'})
