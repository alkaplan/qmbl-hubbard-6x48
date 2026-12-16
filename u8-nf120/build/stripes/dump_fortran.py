"""Patch varbench methods programs/vmc_hubbard/Main_stripes_wf.f to dump the state (dump_wf.txt) and the first
400 VMC samples with Fortran local energies (dump_samples.txt). Usage: python dump_fortran.py <vmc_hubbard dir>,
compile Main_dump.f like Main_stripes_wf.f, run it on VMC-stripes/datprep.d+datasvmc.d (ngen=400)."""
import sys, os
d = sys.argv[1]; src = open(os.path.join(d, "Main_stripes_wf.f")).read()
anchor = "     >,iessw,ieskin,iesup,muf,stripe,ioptir,alphav,par,eig\n"
dump = anchor + """      open(unit=77,file='dump_wf.txt',form='formatted')
      write(77,*) L,nelup,neldo,ioptir
      write(77,*) ((z(i,j),i=1,2*L),j=1,nelup+neldo)
      write(77,*) ((v(i,j),i=1,L),j=1,L)
      write(77,*) ((vSz(i,j),i=1,L),j=1,L)
      write(77,*) (indtnb(i),i=1,3)
      write(77,*) (((ivicnb(i,j,k),i=1,L),j=1,8),k=1,3)
      write(77,*) ((back(i,j),i=1,2),j=1,4)
      write(77,*) ((ivicr(i,j),i=1,L),j=1,indt)
      write(77,*) ((icord(i,j),i=1,L),j=1,idim)
      close(77)
      open(unit=78,file='dump_samples.txt',form='formatted')
"""
src = src.replace(anchor, dump, 1)
a2 = "       else\n        ngg=ngg+1\n        write(12) wbra,wtot,ener,ener2,diagsum,uniform_charge"
assert src.count(a2) == 1
src = src.replace(a2, "       else\n        ngg=ngg+1\n        if(ngg.le.400) write(78,*) ener,(iconf(k,1),k=1,L)\n"
                  "        write(12) wbra,wtot,ener,ener2,diagsum,uniform_charge")
open(os.path.join(d, "Main_dump.f"), "w").write(src)
