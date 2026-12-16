using System;
using System.IO;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Collections.Generic;
class Icono {
    public static void Main(string[] args) {
        int[] sizes={16,24,32,48,64,128,256};
        var images=new List<byte[]>();
        foreach(int size in sizes) {
            using(var b=new Bitmap(size,size,PixelFormat.Format32bppArgb))
            using(var g=Graphics.FromImage(b))
            using(var shape=new GraphicsPath())
            using(var dark=new SolidBrush(Color.FromArgb(17,27,34)))
            using(var lime=new SolidBrush(Color.FromArgb(103,228,226)))
            using(var ms=new MemoryStream()) {
                g.SmoothingMode=SmoothingMode.AntiAlias;
                g.ScaleTransform(size/64f,size/64f);
                shape.AddArc(1,1,26,26,180,90);shape.AddArc(37,1,26,26,270,90);
                shape.AddArc(37,37,26,26,0,90);shape.AddArc(1,37,26,26,90,90);shape.CloseFigure();
                g.FillPath(dark,shape);
                for(int i=0;i<3;i++){
                    int x=8+i*13;
                    g.FillPolygon(lime,new[]{new Point(x,47),new Point(x+14,17),new Point(x+22,17),new Point(x+8,47)});
                }
                b.Save(ms,ImageFormat.Png);images.Add(ms.ToArray());
            }
        }
        using(var bw=new BinaryWriter(File.Create(args[0]))) {
            bw.Write((ushort)0);bw.Write((ushort)1);bw.Write((ushort)sizes.Length);
            int offset=6+sizes.Length*16;
            for(int i=0;i<sizes.Length;i++) {
                bw.Write((byte)sizes[i]);bw.Write((byte)sizes[i]);bw.Write((ushort)0);
                bw.Write((ushort)1);bw.Write((ushort)32);bw.Write(images[i].Length);bw.Write(offset);offset+=images[i].Length;
            }
            foreach(byte[] bytes in images)bw.Write(bytes);
        }
    }
}
