import os
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

def clean_text_for_pdf(text):
    if not text:
        return ""
    
    # Replace smart quotes and common unicode characters that Helvetica doesn't support
    replacements = {
        '\u2018': "'",  # Left single quote
        '\u2019': "'",  # Right single quote
        '\u201c': '"',  # Left double quote
        '\u201d': '"',  # Right double quote
        '\u2013': '-',  # En dash
        '\u2014': '-',  # Em dash
        '\u2022': '*',  # Bullet point
        '\u2122': 'TM', # Trademark
        '\u00a0': ' ',  # Non-breaking space
        '⚠️': '',       # Warning emoji
        '🩺': '',       # Stethoscope
        '🧠': '',       # Brain
        '📊': '',       # Bar chart
        '✅': '',       # Checkmark
        '✔': '',       # Checkmark
        '🕒': '',       # Clock
        '📄': '',       # File
        '📥': '',       # Download
        '🔄': '',       # Refresh
    }
    for orig, rep in replacements.items():
        text = text.replace(orig, rep)
        
    # Standardize other emojis/non-Latin-1 characters to avoid Helvetica crash
    try:
        text = text.encode('latin-1', 'ignore').decode('latin-1')
    except Exception:
        text = text.encode('ascii', 'ignore').decode('ascii')
        
    return text

def generate_pdf_report(image_path, prediction, confidence, probabilities, inference_time, gemini_summary, output_pdf_path):
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)

        # 1. Generate the probability distribution chart using matplotlib
        chart_path = Path(image_path).parent / "temp_distribution_chart.png"
        
        # Plot styling
        fig, ax = plt.subplots(figsize=(6, 2.5), dpi=300)
        
        classes = list(probabilities.keys())
        values = list(probabilities.values())
        
        # Color coding matching user specifications
        diagnosis_color = {
            "NonDemented": "#10B981",
            "VeryMildDemented": "#FBBF24",
            "MildDemented": "#F97316",
            "ModerateDemented": "#EF4444"
        }
        
        bar_colors = [diagnosis_color.get(cls, "#3B82F6") for cls in classes]
        
        # Create horizontal bar chart
        bars = ax.barh(classes, values, color=bar_colors, height=0.6)
        
        # Customize chart appearance
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.xaxis.grid(True, linestyle='--', alpha=0.6, color='#e5e7eb')
        ax.set_axisbelow(True)
        
        # Add value labels to the end of each bar
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                    va='center', ha='left', fontsize=9, fontweight='bold', color='#4b5563')
            
        plt.title("Probability Distribution by Class", fontsize=11, fontweight='bold', pad=10, color='#1f2937')
        plt.xlabel("Probability (%)", fontsize=9, color='#4b5563')
        plt.xlim(0, 100)
        plt.tight_layout()
        
        plt.savefig(chart_path, transparent=True, bbox_inches='tight')
        plt.close()

        # 2. Build the PDF Document
        doc = SimpleDocTemplate(
            output_pdf_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        
        # Custom Styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=24,
            leading=28,
            textColor=colors.HexColor('#0F4C81'),
            spaceAfter=6
        )
        
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#6B7280'),
            spaceAfter=15
        )
        
        section_heading = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=14,
            leading=18,
            textColor=colors.HexColor('#1E3A8A'),
            spaceBefore=12,
            spaceAfter=8,
            keepWithNext=True
        )

        body_style = ParagraphStyle(
            'ReportBody',
            parent=styles['BodyText'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#374151')
        )
        
        disclaimer_style = ParagraphStyle(
            'DisclaimerText',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=8,
            leading=12,
            textColor=colors.HexColor('#EF4444')
        )

        story = []

        # --- HEADER SECTION ---
        story.append(Paragraph("🩺 AI MEDICAL DIAGNOSTIC ASSISTANT", title_style))
        story.append(Paragraph(f"Alzheimer's Disease Detection Report &bull; Generated on {datetime.now().strftime('%d-%m-%Y %H:%M')}", subtitle_style))
        
        # Horizontal Rule
        hr = Table([['']], colWidths=[540])
        hr.setStyle(TableStyle([
            ('LINEBELOW', (0,0), (-1,-1), 1.5, colors.HexColor('#0F4C81')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(hr)
        story.append(Spacer(1, 10))

        # --- PATIENT & SCAN INFORMATION TABLE ---
        story.append(Paragraph("📋 Scan & Session Information", section_heading))
        
        info_data = [
            [
                Paragraph("<b>Filename:</b>", body_style), 
                Paragraph(os.path.basename(image_path), body_style),
            ],
            [
                Paragraph("<b>Status:</b>", body_style), 
                Paragraph("<font color='#10B981'><b>✔ Analysis Completed</b></font>", body_style),
            ]
        ]
        
        info_table = Table(info_data, colWidths=[100, 440])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F9FAFB')),
            ('PADDING', (0,0), (-1,-1), 8),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E5E7EB')),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 15))

        # --- ANALYSIS FINDINGS (MRI & REPORT CARD) ---
        story.append(Paragraph("🧠 Diagnostic Findings", section_heading))
        
        # Format prediction box text
        color_hex = diagnosis_color.get(prediction, '#3B82F6')
        prediction_html = f"""
        <font size="12" color="#4B5563"><b>Predicted Class:</b></font><br/>
        <font size="18" color="{color_hex}"><b>{prediction}</b></font>
        """
        
        # Load and resize the MRI image for the PDF
        mri_flowable = Image(image_path, width=2.2*inch, height=2.2*inch)
        
        findings_data = [
            [
                mri_flowable,
                Paragraph(prediction_html, ParagraphStyle('PredBox', parent=body_style, leading=20))
            ]
        ]
        
        findings_table = Table(findings_data, colWidths=[200, 340])
        findings_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F3F4F6')),
            ('PADDING', (0,0), (-1,-1), 10),
            ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#E5E7EB')),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('ALIGN', (0,0), (0,0), 'CENTER'),
        ]))
        story.append(findings_table)
        story.append(Spacer(1, 15))

        # --- CONFIDENCE DISTRIBUTION CHART ---
        chart_flowable = Image(str(chart_path), width=5.4*inch, height=2.25*inch)
        chart_table = Table([[chart_flowable]], colWidths=[540])
        chart_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(chart_table)
        story.append(Spacer(1, 15))

        # --- AI CLINICAL SUMMARY & DISCUSSION ---
        story.append(PageBreak())  # Push summary to the next page for clean print spacing
        
        story.append(Paragraph("AI Clinical Analysis & Discussion", section_heading))
        
        summary_paragraphs = []
        if gemini_summary:
            # Sanitize text to remove emojis and unsupported unicode chars
            sanitized_summary = clean_text_for_pdf(gemini_summary)
            # Split by double newlines to capture paragraphs
            parts = sanitized_summary.split("\n\n")
            for part in parts:
                clean_part = part.strip().replace("\n", "<br/>")
                if clean_part:
                    summary_paragraphs.append(Paragraph(clean_part, body_style))
                    summary_paragraphs.append(Spacer(1, 6))
        else:
            summary_paragraphs.append(Paragraph("No Gemini Clinical Summary generated. Standard reference values can be referred to in the online panel.", body_style))

        story.extend(summary_paragraphs)
        story.append(Spacer(1, 20))

        # --- DISCLAIMER AND SIGNATURES ---
        disclaimer_box = Table([
            [
                Paragraph("<b> MEDICAL DISCLAIMER:</b> This report is generated by an Artificial Intelligence diagnostic assistant for educational and research support purposes only. It does not constitute a binding clinical diagnosis. Medical decisions, treatments, and diagnoses must always be established by a qualified neurologist or healthcare professional.", disclaimer_style)
            ]
        ], colWidths=[540])
        disclaimer_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FEF2F2')),
            ('PADDING', (0,0), (-1,-1), 10),
            ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#FCA5A5')),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ]))
        story.append(disclaimer_box)
        
        # Build document
        doc.build(story)
        
        # Clean up the temporary chart image
        if chart_path.exists():
            os.remove(chart_path)
            
        return {
            "success": True,
            "path": output_pdf_path
        }

    except Exception as e:
        # Make sure to clean up chart if error happens
        chart_path = Path(image_path).parent / "temp_distribution_chart.png"
        if chart_path.exists():
            os.remove(chart_path)
        return {
            "success": False,
            "error": str(e)
        }
